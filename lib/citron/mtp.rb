require_relative 'qwen35'
require_relative 'qwen4_verifier'
require_relative 'compute'
require_relative 'weights'
require_relative 'images'

module Citron
  # Native Qwen35 MTP block 64: shared token embedding + target hidden state
  # feed eh_proj, a full-attention layer, dense FFN, and the shared LM head.
  class MtpGraph < Qwen35CompletionGraph
    attr_reader :h_input, :h_nextn
    def shared_scratch_threshold = 1024

    def extra_inputs
      inputs = super
      inputs << [@h_input, @emb] if @h_input
      inputs
    end

    def relocate_extra_inputs(resolve)
      super
      @h_input = resolve.call(@h_input) if @h_input
    end

    def extra_transfer_ranges
      @h_nextn ? [[@h_nextn, @emb*@batch]] : []
    end

    def record_aux_outputs(ctx, width)
      return unless @h_nextn
      Compute.output(ctx, @h_nextn*4, width*@emb*4)
    end

    private

    def weight_key(name)
      return name if name.start_with?('blk.')
      return "blk.64.#{name}" if name.start_with?('nextn.')
      @layer ? "blk.#{@layer}.#{name}" : name
    end

    def concat(a, b, width)
      total = 2 * width
      out = alloc(total)
      record(0, (total + 63)/64, 46, a, b, out, width, total)
      out
    end

    def head_input(x)
      name = @model.tensors.key?('blk.64.nextn.shared_head_norm.weight') ? 'nextn.shared_head_norm' : 'output_norm'
      @h_nextn = scalar_norm(x, name, @emb)
    end

    def build_layer(x, layer)
      @layer = layer
      start = @dispatches.size
      @h_input ||= alloc(@emb)
      h_norm = scalar_norm(@h_input, 'nextn.hnorm', @emb)
      e_norm = scalar_norm(x, 'nextn.enorm', @emb)
      concat = concat(e_norm, h_norm, @emb)
      cur = fused_projection(concat, weight('nextn.eh_proj.weight'))
      inpSA = cur
      mixed = scalar_norm(cur, 'attn_norm', @emb)
      branch = attention(mixed)
      cur = elementwise(4, branch, inpSA, @emb)
      ffn_residual = cur
      normalized = scalar_norm(cur, 'post_attention_norm', @emb)
      hidden = fused_projection(normalized, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
      ffn = matrix('ffn_down', hidden)
      output = elementwise(4, ffn, ffn_residual, @emb)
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
  end

  class MtpPrefillGraph < MtpGraph
    def self.tail_modes(batch, tokens=nil, dynamic: false, cached: false)
      modes = Qwen35PromptGraph.tail_modes(batch, tokens, dynamic: dynamic, cached: cached)
      extra = {1=>9, 2=>2, 3=>3, 4=>4, 5=>5, 6=>6, 7=>7, 8=>8}
      known = modes.to_h { |width,_mode| [width,true] }
      extra.each { |width,mode| modes << [width,mode] unless known[width] }
      modes.sort_by { |width,_mode| -width }
    end

    private

    # The draft prefill graph only stages K/V rows; it never needs the full
    # last-layer prompt schedule for logits.
    def build_full_last_layer_schedules; end
  end

  class MtpDecodeGraph < MtpGraph
  end

  # Draft KV cache is filled from target hidden states shifted right by one
  # token. Draft proposals chain the MTP hidden state for each next token.
  class MtpDrafter
    attr_reader :position

    def initialize(model, capacity, batch, prompt_tokens, gpu_index: nil, lifetime: nil, width: 4, images: nil, parent: nil, candidates: 10, dynamic_tails: false, cached_tails: false, rope_options: nil)
      @model, @capacity, @batch, @width, @images, @lifetime = model, capacity, batch, width, images, lifetime
      @emb = model.metadata.fetch('qwen35.embedding_length')
      @prefill_graph = MtpPrefillGraph.new(model, [64], capacity, batch: batch, prompt_tokens: prompt_tokens,
                                          prompt_cache_layer: 64, logits: false, checkpoints: false, dynamic_tails: dynamic_tails,
                                          cached_tails: cached_tails, rope_options: rope_options)
      @prefill_graph.run(resident: true, gpu_index: gpu_index, readback: false, lifetime: lifetime, parent: parent) do |ctx, arena, _|
        @prefill_ctx, @prefill_arena = ctx, arena
      end
      @decode_graph = MtpDecodeGraph.new(model, [64], capacity, batch: 1, logits: true, candidates: candidates, checkpoints: false, rope_options: rope_options)
      @decode_graph.run(resident: true, gpu_index: gpu_index, readback: true, lifetime: lifetime, parent: @prefill_ctx) do |ctx, arena, _|
        @decode_ctx, @decode_arena = ctx, arena
      end
      @prefill_chain = [@prefill_ctx]
      @decode_chain = [@decode_ctx]
      @embedding = Qwen35Embedding.new(model)
      lifetime&.defer { @embedding.close }
      @rope = RotaryPositions.new(@images)
      @draft_tokens = []
      @pending_h = "\0" * (@emb*4)
      @position = 0
      @tails = @prefill_graph.instance_variable_get(:@tails) || {}
    end

    def flush_injection = nil
    def kv_bytes(tokens) = @decode_graph.kv_bytes(tokens)
    def state_bytes = kv_bytes(@position) + @emb*4 + @position*4

    def process_prefill_batch(pos, ids, hidden_rows)
      width = ids.size
      raise 'invalid draft prefill batch' unless pos == @position && width.between?(1,@batch) && hidden_rows && hidden_rows.bytesize == width*@emb*4
      h_bytes = width == 1 ? @pending_h : @pending_h + hidden_rows.byteslice(0,(width-1)*@emb*4)
      active = [[@prefill_graph,@prefill_ctx,@prefill_arena]]
      @embedding.write_inputs(active, ids, @images)
      @prefill_arena[@prefill_graph.h_input*4, width*@emb*4] = h_bytes
      @prefill_arena[@prefill_graph.position*4, width*4] = (pos...pos+width).to_a.pack('L<*')
      words = @rope.append(ids)
      Qwen35Embedding.write_rope(active, words, head: true)
      Compute.check(Compute.run_chain(@prefill_chain, 1, prefill_mode(width)))
      transfer_rows(pos, width)
      @pending_h = hidden_rows.byteslice((width-1)*@emb*4, @emb*4)
      @draft_tokens.concat(ids)
      @position = pos + width
    end

    def process_last_prompt(pos, id)
      raise 'invalid draft prompt token' unless pos == @position
      active = [[@prefill_graph,@prefill_ctx,@prefill_arena]]
      @embedding.write_inputs(active, [id], @images)
      @prefill_arena[@prefill_graph.h_input*4, @emb*4] = @pending_h
      @prefill_arena[@prefill_graph.position*4, 4] = [pos].pack('L<')
      words = @rope.append([id])
      Qwen35Embedding.write_rope(active, words, head: true)
      Compute.check(Compute.run_chain(@prefill_chain, 1, prefill_mode(1)))
      transfer_rows(pos, 1)
      @draft_tokens.concat([id])
      @position = pos + 1
    end

    def set_pending(hidden_rows)
      raise 'invalid pending hidden row' unless hidden_rows && hidden_rows.bytesize >= @emb*4
      @pending_h = hidden_rows.byteslice(0, @emb*4)
    end

    def process_decode_token(pos, token, hidden_rows)
      raise 'invalid draft decode token' unless pos == @position
      active = [[@prefill_graph,@prefill_ctx,@prefill_arena]]
      @embedding.write_inputs(active, [token], @images)
      @prefill_arena[@prefill_graph.h_input*4, @emb*4] = @pending_h
      @prefill_arena[@prefill_graph.position*4, 4] = [pos].pack('L<')
      words = @rope.append([token])
      Qwen35Embedding.write_rope(active, words, head: true)
      Compute.check(Compute.run_chain(@prefill_chain, 1, prefill_mode(1)))
      transfer_rows(pos, 1)
      @pending_h = hidden_rows.byteslice(0, @emb*4)
      @draft_tokens.concat([token])
      @position = pos + 1
    end

    def propose(pos, anchor, width, sampling, rng, confidence, adaptive)
      raise 'invalid draft proposal position' unless pos == @position
      proposals = []
      confidences = [] if adaptive
      h_row = @pending_h
      token = anchor
      (width-1).times do |i|
        step_pos = pos + i
        words = @rope.append([token])
        write_decode_inputs(step_pos, token, h_row, words)
        Compute.check(Compute.run_chain(@decode_chain, 1, 0))
        raw = @decode_arena[@decode_graph.output*4, @decode_graph.output_size*4]
        pairs = raw.unpack('L<e'*(raw.bytesize/8)).each_slice(2).to_a
        ids = pairs.map(&:first)
        logits = pairs.map(&:last)
        temp = sampling.temperature
        q = Sampling.distribution(ids, logits, temp)
        if adaptive || confidence.positive?
          conf = temp.zero? ? Sampling.distribution(ids, logits, 1.0).values.max : q.values.max
          break if !adaptive && conf < confidence
          confidences << conf if adaptive
        end
        id = Sampling.draw(q, rng)
        proposals << [id, q]
        h_row = @decode_arena[@decode_graph.h_nextn*4, @emb*4]
        token = id
      end
      @rope.truncate(pos)
      adaptive ? proposals.first(adaptive.choose(confidences, confidence)) : proposals
    end

    def after_verify(pos, accepted_count, block, proposals_size, hidden_rows)
      raise 'invalid draft verification batch' unless pos == @position && block.size == proposals_size + 1
      width = block.size
      raise 'invalid draft verification width' unless width.between?(1, @batch) && hidden_rows && hidden_rows.bytesize == width*@emb*4
      h_bytes = width == 1 ? @pending_h : @pending_h + hidden_rows.byteslice(0,(width-1)*@emb*4)
      active = [[@prefill_graph,@prefill_ctx,@prefill_arena]]
      @embedding.write_inputs(active, block, @images)
      @prefill_arena[@prefill_graph.h_input*4, width*@emb*4] = h_bytes
      @prefill_arena[@prefill_graph.position*4, width*4] = (pos...pos+width).to_a.pack('L<*')
      words = @rope.append(block)
      Qwen35Embedding.write_rope(active, words, head: true)
      Compute.check(Compute.run_chain(@prefill_chain, 1, prefill_mode(width)))
      transfer_rows(pos, width)
      @pending_h = hidden_rows.byteslice((accepted_count-1)*@emb*4, @emb*4)
      @draft_tokens = @draft_tokens.first(pos) + block.first(accepted_count)
      @rope.truncate(pos + accepted_count)
      @position = pos + accepted_count
    end

    def snapshot
      kv = @position.zero? ? [] : @decode_graph.transfer_kv_range(@decode_ctx, 0, @position)
      [@position, @pending_h, @draft_tokens.dup, kv]
    end

    def rewind(snapshot)
      position = snapshot ? snapshot[0] : 0
      @position = position
      @draft_tokens = []
      @pending_h = "\0" * (@emb*4)
      @rope = RotaryPositions.new(@images)
      return unless snapshot
      _, pending, tokens, kv = snapshot
      @pending_h = pending
      @draft_tokens = tokens.dup
      @rope.sync(@draft_tokens)
      @decode_graph.transfer_kv_range(@decode_ctx, 0, position, kv) if position.positive?
    end

    private

    def prefill_mode(width)
      return 1 if width == @batch
      mode = @tails.find { |_, entry| entry.first == width }&.first
      raise ArgumentError, "unsupported draft prefill width #{width}" unless mode
      mode
    end

    def write_decode_inputs(pos, token, h_row, words)
      active = [[@decode_graph,@decode_ctx,@decode_arena]]
      @embedding.write_inputs(active, [token], @images)
      @decode_arena[@decode_graph.h_input*4, @emb*4] = h_row
      @decode_arena[@decode_graph.position*4, 4] = [pos].pack('L<')
      Qwen35Embedding.write_rope(active, words, head: true)
    end

    def transfer_rows(pos, count)
      data = @prefill_graph.transfer_kv_range(@prefill_ctx, pos, count)
      @decode_graph.transfer_kv_range(@decode_ctx, pos, count, data)
    end
  end
end
