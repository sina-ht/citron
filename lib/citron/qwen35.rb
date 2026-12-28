require_relative 'qwen4_prompt_graph'
require_relative 'qwen4_verifier'

module Citron
  # Dense Qwen35 trunk. Linear-attention layers use separate QKV/gate and
  # alpha/beta projections; full-attention layers use the base attention path.
  class Qwen35 < Qwen4
    def self.prefill_batch(tokens, verifier: false, model: nil, capacity: nil, looped: nil)
      raise ArgumentError, '--looped is unsupported for qwen35' if looped
      # The stock Q8_0 file fits Strix Halo's 74 GiB device-local heap even at
      # 256K context with batch 768, and its wider prompt tails cover medium
      # prompts faster than batch 32. Requantized files keep batch 32 for short
      # prompts so they can fit the RX 7900 XTX at larger contexts.
      if model && model.metadata['general.file_type'] == 7 && tokens >= 64
        return 768
      end
      return 32 if tokens < 4096
      verifier ? 512 : 768
    end

    def initialize(*args, mtp: false, **kwargs)
      @mtp = mtp
      super(*args, **kwargs)
    end

    private

    def meta(key) = @model.metadata.fetch("qwen35.#{key}")

    def alloc(words, rows: @batch)
      if @batch >= 32
        offset = @next_temporary
        @temporary[offset] = words * rows
        @next_temporary += words * rows
        raise RangeError, 'temporary layout exceeds uint32' if @next_temporary >= 2**32
      else
        offset = reserve(words * rows)
      end
      @strides[offset] = words
      offset
    end

    def attention_workspace(stride, slots)
      return alloc(stride, rows: slots) if @batch >= 32
      super
    end

    def streams = 1
    def input_width = @emb

    def extra_inputs
      inputs = []
      inputs << [@rope_input,ROPE_WORDS] if @rope_input
      inputs << [@penalty_input,Sampling::HISTORY] if @penalty_input
      inputs << [@reasoning_input,1] if @reasoning_input
      inputs
    end

    def relocate_extra_inputs(resolve)
      @rope_input = resolve.call(@rope_input) if @rope_input
      @penalty_input = resolve.call(@penalty_input) if @penalty_input
      @reasoning_input = resolve.call(@reasoning_input) if @reasoning_input
    end

    def prepare_prompt_workspace
      stride = 4 * meta('ssm.time_step_rank')
      @delta_coefficients ||= @shared_scratch ? scratch_prefix(:coefficients,@batch*stride) : reserve(@batch*stride)
      @strides[@delta_coefficients] = stride
    end

    def attention_selection(_x)
      @sparse = false
      [0, @position, @capacity]
    end

    def write_attention_cache(vec, blocks, _dim)
      cache = reserve(@capacity * blocks * 9)
      @kv_layout << [cache, blocks*9, 1]
      record(0, blocks, 6, vec, cache, @position, blocks)
      cache
    end

    def full_attention?(layer)
      ((layer + 1) % meta('full_attention_interval')).zero?
    end

    def head_input(x)
      @mtp ? x : scalar_norm(x, 'output_norm', @emb)
    end

    # Scalar decode RMS norm for a 5120-channel row. When the next op packs
    # this normalized output for a projection, fuse the norm and Q8 packing
    # into one dispatch. Verification rows keep the generic norm and prepare
    # ops; prompt tails never use this row unit.
    def scalar_norm(x, name, dim = @emb, heads = 1)
      weight_offset = weight(name + '.weight').first
      out = alloc(dim * heads)
      record(0, heads, 0, x, weight_offset, out, dim, @eps)
      op = @dispatches.last
      if dim == @emb && heads == 1 && @emb == 5120
        unit = row_unit(op, op) do |stride, rows|
          qx = unit.state[:qx]
          pack_op = unit.last
          if qx && !pack_op.equal?(op)
            params = [x, weight_offset, out, qx, dim, @eps, stride.(x), stride.(out), stride.(qx)]
            [[prompt_kernel('qwen35_norm_pack_scalar'), 1, params, rows]]
          elsif rows == 1
            [[prompt_kernel('qwen35_norm_scalar'), 1, [x, weight_offset, out, dim, @eps]]]
          else
            entries = [[0, op[1], op[2]]]
            entries << [2, pack_op[1], pack_op[2]] unless pack_op.equal?(op)
            entries
          end
        end
        @pack_after = [unit, out]
      end
      out
    end

    def build_layer(x, layer)
      @layer = layer
      start = @dispatches.size
      mixed = scalar_norm(x, 'attn_norm', @emb)
      branch = full_attention?(layer) ? attention(mixed, residual: x) : recurrent(mixed, residual: x)
      x = branch
      normalized = scalar_norm(x, 'post_attention_norm', @emb)
      hidden = fused_projection(normalized, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
      output = matrix('ffn_down', hidden, residual: x)
      if @prompt_cache_layer == layer
        prefix = @dispatches.drop(start)
        cache = prefix.rindex { |kernel,_,args| kernel==0 && args.first==6 }
        if cache
          @cache_only_prompt = @dispatches.take(start) + prefix.take(cache+1).reject do |kernel,_,args|
            (kernel>=KERNELS.size && @unused_prompt_queries.include?(args[2])) ||
              (kernel==0 && args.first==5 && @unused_prompt_queries.include?(args[1]))
          end
        end
      end
      @checkpoints[layer] = output if @keep_checkpoints
      output
    end

    def prompt_operations
      return @dispatches if @full_last_layer_prompt
      return @cache_only_prompt if @cache_only_prompt && !@saving_prefix && !@mtp
      return short_operations if @batch<=8 && !@split_ffn
      @dispatches
    end

    def recurrent(x, residual: 0)
      width, kh, vh = %w[state_size group_count time_step_rank].map { |k| meta("ssm.#{k}") }
      channels = width * (2*kh+vh)
      z = width * vh
      qkvz = alloc(channels + z)
      fused_projection(x, weight('attn_qkv.weight'), dest: qkvz, out_offset: 0, stride: channels+z)
      fused_projection(x, weight('attn_gate.weight'), dest: qkvz, out_offset: channels, stride: channels+z)
      alpha = matrix('ssm_alpha', x)
      beta = matrix('ssm_beta', x)
      conv = alloc(channels)
      filter, history = weight('ssm_conv1d.weight').first, state(channels*3)
      record(0, (channels+63)/64, 1, qkvz, filter, history, conv, channels)
      conv_op = @dispatches.last
      core = alloc(width*vh)
      dt_bias, ssm_a = weight('ssm_dt.bias').first, weight('ssm_a').first
      delta_state = recurrent_state(width*width*vh)
      record(0, width*vh, 2, conv, alpha, beta, dt_bias, ssm_a, delta_state, core, 0, 0, width, kh, @eps)
      delta_op = @dispatches.last
      if width == 128
        eps = @eps
        inputs, coefficients = recurrent_inputs(SELECT_ROWS*channels), recurrent_inputs(SELECT_ROWS*4*vh)
        recurrent_commit(inputs, coefficients, delta_state, kh, vh) if inputs
        row_unit(conv_op, delta_op) do |stride, rows|
          if rows == 1
            [[0, conv_op[1], conv_op[2]], [prompt_kernel('qwen4_delta_scalar'), delta_op[1]/16, delta_op[2]]]
          else
            conv_saved = prefix_state(history)
            input = [qkvz,filter,history,inputs,conv_saved,rows,alpha,beta,dt_bias,ssm_a,coefficients,
                     kh,vh,eps,stride.(qkvz),stride.(conv_saved)]
            update = [inputs,coefficients,delta_state,core,kh,vh,rows]
            [[prompt_kernel('qwen35_delta_input'),kh+vh*width/256,input,1],
             [prompt_kernel('qwen35_verify_delta'),width*vh/16,update,1]]
          end
        end
      end
      gate = view(qkvz, channels)
      start = @dispatches.size
      normalized = norm(core, 'ssm_norm', width, vh)
      gated = elementwise(3, gate, normalized, width*vh)
      output = matrix('ssm_out', gated, residual: residual)
      norm_op, _, pack_op = @dispatches[start,3]
      if width == 128 && pack_op[0] == 2 && pack_op[2][0] == gated
        norm_weight, eps, qx = norm_op[2][2], norm_op[2][5], pack_op[2][5]
        row_unit(norm_op, pack_op, tails: true) do |stride|
          params = [core,norm_weight,gate,gated,qx,eps,*[core,gate,gated,qx].map(&stride),128]
          [[prompt_kernel('qwen35_ssm_gate_q8'),vh,params]]
        end
        if @batch>=64 && TILES.key?(weight('ssm_out.weight')[1].type)
          @recurrent_pack[normalized] = [gate,gated,@quantized.fetch(gated)]
          @recurrent_gated[gated] = true
        end
      end
      output
    end

    def prompt_op(kernel, groups, args, first, count)
      if first.zero? && count >= 64 && kernel.zero? && args.first.zero? && (pack = @recurrent_pack[args[3]])
        gate, gated, q8 = pack
        params = [args[1], args[2], gate, gated, q8, args[5],
                  @strides.fetch(args[1]), @strides.fetch(gate), @strides.fetch(gated), @strides.fetch(q8), args[4]]
        @prompt_dispatches << [prompt_kernel('qwen35_ssm_gate_q8'), params.pack('L*').ljust(64, "\0"), groups, count]
        return
      end
      return if first.zero? && count >= 64 && kernel.zero? && args.first == 3 && @recurrent_gated.key?(args[3])
      super
    end
  end

  # Plain token embedding gather. The model is single-shard and has no PLE rows.
  class Qwen35Embedding
    attr_reader :width, :vocab

    def initialize(model)
      @embedding = model.tensors.fetch('token_embd.weight')
      @width, @vocab = @embedding.dims
      @main = Weights::MappedRows.new(model.path,@embedding)
    rescue StandardError
      @main&.close
      raise
    end

    def checkpoint = nil
    def restore(_history) = nil
    def advance_history(_id) = nil

    def next_token(id) = tokens([id])

    def tokens(ids)
      @main.gather(ids,1)
    end

    def write_inputs(active,ids,images=nil)
      plain = images ? Images.plain(ids) : ids
      graph,_,arena = active.first
      prefetch = ids.size <= 8
      @main.gather_packed(plain.pack('L*'),1,prefetch:prefetch) { |bytes| arena.pointer(graph.input*4,bytes) }
      if images
        ids.each_with_index do |id,j|
          next unless id.negative?
          row = images.row(id)
          arena[(graph.input+j*@width)*4,row.bytesize] = row
        end
      end
    end

    def self.write_rope(active,words,head: true)
      active.each do |g,_,arena|
        next unless g.rope_input
        next if !head && g==active.last.first
        arena[g.rope_input*4,words.bytesize] = words
      end
    end

    def close
      @main.close
    end
  end

  class Qwen35PromptGraph < Qwen35
    include PromptGraph

    def self.tail_modes(batch, tokens=nil, dynamic: false, cached: false)
      PromptGraph::ClassMethods.instance_method(:tail_modes).bind_call(self,batch,tokens,dynamic:dynamic,cached:cached,coalesce:true)
    end

    private

    def build_layer(x, layer)
      output = super
      if @mtp && layer == meta('block_count') - meta('nextn_predict_layers') - 1
        @layer = nil
        output = scalar_norm(output, 'output_norm', @emb)
        @hidden_output = true
      end
      output
    end

    def record_aux_outputs(ctx, width)
      return unless @hidden_output && width > 1
      Compute.output(ctx, @output*4, width*@output_size*4)
    end
  end

  class Qwen35CompletionGraph < Qwen35PromptGraph
    def full_mode_for(width) = @full_modes&.[](width)
    def shared_scratch_threshold = 768

    private

    def build_prompt_schedule
      super
      mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
      build_tail_schedules { super }
      build_full_last_layer_schedules
    end

    def build_full_last_layer_schedules
      return unless @cache_only_prompt
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @full_last_layer_prompt = true
      @full_modes = {}
      @full_tails = {}
      @full_modes[@batch] = 2
      Graph.instance_method(:build_prompt_schedule).bind_call(self)
      mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
      @full_tails[2] = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @tail_modes.each_with_index do |(width,_mode),i|
        @batch = width
        @expert_order = nil
        Graph.instance_method(:build_prompt_schedule).bind_call(self)
        mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
        mode = 3 + i
        @full_modes[width] = mode
        @full_tails[mode] = [width,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @full_last_layer_prompt = false
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
    end
  end

  # Verification graph for Qwen35. State operands and commit modes match Qwen4;
  # dense FFN weights have no expert slices.
  class Qwen35VerifierGraph < Qwen35PromptGraph
    WIDTH_MODES = {1=>0, 2=>2, 3=>16, 4=>3, 5=>17, 6=>18, 7=>19, 8=>4}.freeze
    SAVE = 5
    RESTORE = 6
    COMMIT_MODES = {1=>7, 2=>8, 3=>9, 4=>10, 5=>11, 6=>12, 7=>13, 8=>24}.freeze
    PROMPT_FEATURES = 15
    TAIL_WIDTH = 32
    STATE_OPERANDS = {1=>3,28=>5,29=>2}.freeze
    attr_reader :raw_logits, :vocab_size, :tap

    def initialize(*args, taps: [], device_features: false, **kwargs)
      @prefix_states = {}
      @recurrent_commits = []
      @device_features = device_features
      @tap_layers = taps
      super(*args, **kwargs)
      @copies = @zero.map { |src,words| [src,reserve(words),words] }
    end

    def active_weight_bytes(gguf: false)
      @weights.values.sum do |_,t,expand|
        rows = t.dims.drop(1).reduce(1,:*)
        rows * (gguf ? Weights.row_size(t) : weight_row_bytes(t, expand))
      end
    end

    def head_weight
      @weights.fetch('output.weight').first
    end

    def verification_times(ctx, width)
      prompt_times(ctx,*@verify.fetch(width))
    end

    private

    def mix(x, prefix, **kwargs)
      result = super
      if prefix == 'hc_attn' && @tap_layers.include?(@layer)
        raise 'multiple feature taps in one group' if @tap
        @tap = result.first
      end
      result
    end

    def state(words, rows: true)
      live = super(words)
      return live unless rows
      saved = reserve(9*words)
      @prefix_states[live] = saved
      @strides[saved] = words
      live
    end

    def recurrent_state(words) = state(words, rows: false)
    def recurrent_inputs(words) = reserve(words)
    def recurrent_commit(inputs, coefficients, state, kh, vh)
      @recurrent_commits << [inputs, coefficients, state, kh, vh]
    end

    def prompt_op(kernel, groups, args, first, count)
      if @saving_prefix && kernel.zero? && (operand = STATE_OPERANDS[args.first])
        args = args.dup
        args[13] = @prefix_states.fetch(args[operand])
        args[14] = @batch
      end
      super
    end

    def prefix_state(state) = @prefix_states.fetch(state)

    def token_fields(op)
      @saving_prefix && STATE_OPERANDS.key?(op) ? super+[13] : super
    end

    def compact_tap? = @shared_scratch && @device_features && @batch > 2048 && @tap
    def pinned_temporaries = compact_tap? ? super : super + [@tap].compact

    def pack_temporaries(spans, base, others = [])
      spans.fetch(@tap)[1] = @dispatches.size if compact_tap?
      super
    end

    def relocate_extra_inputs(resolve)
      super
      if @tap
        @tap = resolve.call(@tap)
        if compact_tap?
          @tap_source = @tap
          @tap = reserve(@emb*2048)
        end
      end
    end

    def relocate_extra_schedules(resolve)
      super
      @verify.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def extra_transfer_ranges
      ranges = []
      ranges << [@tap,@emb*@batch] if @tap && !@device_features
      ranges << [@raw_logits,@vocab_size] if @raw_logits
      ranges
    end

    def record_aux_outputs(ctx, width)
      super
      if @tap_source
        rows = [width,2048].min
        Compute.link(ctx,ctx,@tap*4,(@tap_source+(width-rows)*@emb)*4,rows*@emb*4)
      end
      return unless @tap && !@device_features
      return if width == @batch && width > TAIL_WIDTH
      Compute.output(ctx,@tap*4,width*@emb*4)
    end

    def select_output(greedy)
      @raw_logits, @vocab_size = @output, @output_size
      super
    end

    def build_prompt_schedule
      max_batch = @batch
      raise 'verifier needs storage for at least eight rows' if max_batch < 8
      super
      main = [@prompt_base,@prompt_params,@prompt_dispatches]
      @verify = {}
      @saving_prefix = true
      @param_prefixes = {}
      WIDTH_MODES.keys.reverse_each do |width|
        next if width == 1
        @batch = width
        @expert_order = nil
        if width == max_batch && @zero.empty?
          @verify[width] = main
        else
          super
          mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
          @verify[width] = [@prompt_base,@prompt_params,@prompt_dispatches]
        end
      end
      @param_prefixes = nil
      @commit_kernel = prompt_kernel('qwen35_delta_commit') unless @recurrent_commits.empty?
      @saving_prefix = false
      @batch = max_batch
      @prompt_base,@prompt_params,@prompt_dispatches = main
      build_tail_schedules { super }
    end

    def upload_extra_parameters(arena)
      super
      @verify.each_value { |base,data,_| arena[base*4,data.bytesize] = data }
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      @verify.each do |width,(_,_,dispatches)|
        mode = WIDTH_MODES.fetch(width)
        if (replay = ENV['CITRON_REPLAY'])
          names = replay.split(',')
          kernels = @prompt_kernels.invert
          dispatches = dispatches.flat_map do |d|
            name = kernels[d[0]]&.first.to_s
            if name.start_with?('decode_qwen4_prompt')
              word = d[1].unpack1('L')*16
              b,ps, = @verify.values.find { |b,ps,_| word >= b && word < b+ps.bytesize/4 }
              name = "op#{ps.byteslice((word-b)*4,4).unpack1('L')}" if b
            end
            names.any? { |n| name == n || (n.end_with?('*') && name.start_with?(n.chomp('*'))) } ? [d,d] : [d]
          end
        end
        Compute.check(Compute.begin_extra(ctx, mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
      if @batch > TAIL_WIDTH && !@device_features
        Compute.check(Compute.begin_extra(ctx,PROMPT_FEATURES-2))
        Compute.output(ctx,@tap*4,@batch*@emb*4) if @tap
        Compute.check(Compute.finish(ctx))
      end
      [[SAVE,nil],[RESTORE,nil],*COMMIT_MODES.map(&:reverse)].each do |mode,rows|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        regions = @copies.filter_map do |live,saved,words|
          if mode == SAVE
            [live,saved,words]
          elsif mode == RESTORE
            [saved,live,words]
          elsif (snapshots = @prefix_states[live])
            [snapshots+rows*words,live,words]
          end
        end
        Compute.local_copies(ctx,regions.flatten.map { |v| v*4 }.pack('Q*'),regions.size) unless regions.empty?
        if rows
          @recurrent_commits.each_with_index do |(inputs,coefficients,state,kh,vh),i|
            params = [inputs,coefficients,state,kh,vh,rows].fill(0,6...16).pack('L16')
            record_grid(ctx,@commit_kernel,params,128*vh/16,1,i+1 < @recurrent_commits.size)
          end
        end
        Compute.output(ctx,@raw_logits*4,@vocab_size*4) if @raw_logits && mode == SAVE
        Compute.check(Compute.finish(ctx))
      end
    end
  end

  class Qwen35Verifier < Qwen4Verifier
    def hidden_rows(width)
      graph, _, arena = @active[-2]
      arena[graph.output*4, width*graph.emb*4]
    end
  end

  module ModelSupport
    def self.architecture(model) = model.metadata.fetch('general.architecture')
    def self.qwen35?(model) = model && architecture(model) == 'qwen35'
    def self.meta(model, key) = model.metadata.fetch("#{architecture(model)}.#{key}")
    def self.context_length(model) = meta(model,'context_length')
    def self.layers(model) = meta(model,'block_count') - meta(model,'nextn_predict_layers')
    def self.model_class(model) = qwen35?(model) ? Qwen35 : Qwen4
    def self.prompt_graph_class(model) = qwen35?(model) ? Qwen35PromptGraph : Qwen4PromptGraph
    def self.completion_graph_class(model) = qwen35?(model) ? Qwen35CompletionGraph : Qwen4CompletionGraph
    def self.verifier_graph_class(model) = qwen35?(model) ? Qwen35VerifierGraph : Qwen4VerifierGraph
    def self.embedding_class(model) = qwen35?(model) ? Qwen35Embedding : Qwen4Embedding
    def self.prefill_batch(tokens, verifier: false, model: nil, capacity: nil, looped: nil)
      model_class(model).prefill_batch(tokens, verifier: verifier, model: model, capacity: capacity, looped: looped)
    end
    def self.validate_model(model, capacity)
      arch = architecture(model)
      raise ArgumentError, 'expected a qwen4exp or qwen35 checkpoint' unless %w[qwen4exp qwen35].include?(arch)
      maximum = context_length(model)
      raise ArgumentError, "context size must be between 1 and #{maximum}" unless capacity.between?(1,maximum)
    end
    def self.dflash2_adaptive_default?(model, tokens)
      qwen35?(model) || tokens < 64 || tokens > 256
    end
    def self.validate_rope_options(options)
      opts = options || {}
      if opts[:rope_scaling_type]
        type = opts[:rope_scaling_type].to_s.downcase
        raise ArgumentError, "unsupported rope scaling type #{type}" unless %w[none linear yarn].include?(type)
      end
      if opts[:rope_scale] && opts[:rope_scale].to_f <= 0.0
        raise ArgumentError, 'rope scale must be positive'
      end
      if opts[:rope_freq_base] && opts[:rope_freq_base].to_f <= 0.0
        raise ArgumentError, 'rope base frequency must be positive'
      end
      if opts[:rope_freq_scale] && opts[:rope_freq_scale].to_f <= 0.0
        raise ArgumentError, 'rope frequency scale must be positive'
      end
      if opts[:yarn_orig_ctx] && opts[:yarn_orig_ctx].to_i <= 0
        raise ArgumentError, 'yarn original context must be positive'
      end
      if opts[:yarn_ext_factor] && opts[:yarn_ext_factor].to_f < 0.0
        raise ArgumentError, 'yarn extrapolation factor must be nonnegative'
      end
      if opts[:yarn_attn_factor] && opts[:yarn_attn_factor].to_f < 0.0
        raise ArgumentError, 'yarn attention factor must be nonnegative'
      end
      if opts[:yarn_beta_slow] && opts[:yarn_beta_slow].to_f <= 0.0
        raise ArgumentError, 'yarn beta slow must be positive'
      end
      if opts[:yarn_beta_fast] && opts[:yarn_beta_fast].to_f <= 0.0
        raise ArgumentError, 'yarn beta fast must be positive'
      end
    end
  end
end
