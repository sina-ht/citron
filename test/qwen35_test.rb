require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/qwen35'
require_relative '../lib/citron/mtp'
require_relative '../lib/citron/prompt_cache'
require_relative '../lib/citron/chat'
require_relative '../lib/citron/sampling'

class Qwen35Test < Minitest::Test
  FakeTensor = Struct.new(:name, :type, :dims, :offset)
  FakeModel = Struct.new(:metadata, :tensors, :path)

  def fake_model
    meta = {
      'general.architecture' => 'qwen35',
      'general.file_type' => 7,
      'qwen35.context_length' => 262144,
      'qwen35.block_count' => 65,
      'qwen35.nextn_predict_layers' => 1,
      'qwen35.embedding_length' => 5120,
      'qwen35.feed_forward_length' => 17408,
      'qwen35.attention.layer_norm_rms_epsilon' => 1e-6,
      'qwen35.attention.head_count' => 24,
      'qwen35.attention.head_count_kv' => 4,
      'qwen35.attention.key_length' => 256,
      'qwen35.attention.value_length' => 256,
      'qwen35.rope.dimension_count' => 64,
      'qwen35.rope.dimension_sections' => [11, 11, 10, 0],
      'qwen35.rope.freq_base' => 10000000.0,
      'qwen35.full_attention_interval' => 4,
      'qwen35.ssm.state_size' => 128,
      'qwen35.ssm.group_count' => 16,
      'qwen35.ssm.time_step_rank' => 48,
      'qwen35.ssm.inner_size' => 6144,
      'qwen35.ssm.conv_kernel' => 4,
      'tokenizer.ggml.pre' => 'qwen35'
    }
    tensors = {}
    offset = 0
    add = lambda do |name, type, dims|
      tensors[name] = FakeTensor.new(name, type, dims, offset)
      offset += 1
    end
    add_layer = lambda do |layer, full|
      b = "blk.#{layer}."
      add.call(b + 'attn_norm.weight', 'F32', [5120])
      add.call(b + 'post_attention_norm.weight', 'F32', [5120])
      if full
        add.call(b + 'attn_q.weight', 'BF16', [5120, 12288])
        add.call(b + 'attn_k.weight', 'BF16', [5120, 1024])
        add.call(b + 'attn_v.weight', 'BF16', [5120, 1024])
        add.call(b + 'attn_output.weight', 'Q8_0', [6144, 5120])
        add.call(b + 'attn_q_norm.weight', 'F32', [256])
        add.call(b + 'attn_k_norm.weight', 'F32', [256])
      else
        add.call(b + 'attn_qkv.weight', 'Q8_0', [5120, 10240])
        add.call(b + 'attn_gate.weight', 'Q8_0', [5120, 6144])
        add.call(b + 'ssm_alpha.weight', 'Q8_0', [5120, 48])
        add.call(b + 'ssm_beta.weight', 'Q8_0', [5120, 48])
        add.call(b + 'ssm_conv1d.weight', 'F32', [4, 10240])
        add.call(b + 'ssm_dt.bias', 'F32', [48])
        add.call(b + 'ssm_a', 'F32', [48])
        add.call(b + 'ssm_norm.weight', 'F32', [128])
        add.call(b + 'ssm_out.weight', 'Q8_0', [6144, 5120])
      end
      add.call(b + 'ffn_gate.weight', 'Q8_0', [5120, 17408])
      add.call(b + 'ffn_up.weight', 'Q8_0', [5120, 17408])
      add.call(b + 'ffn_down.weight', 'Q8_0', [17408, 5120])
    end
    add_layer.call(0, false)
    add_layer.call(3, true)
    add_layer.call(63, true)
    b = 'blk.64.'
    add.call(b + 'attn_norm.weight', 'F32', [5120])
    add.call(b + 'post_attention_norm.weight', 'F32', [5120])
    add.call(b + 'attn_q.weight', 'BF16', [5120, 12288])
    add.call(b + 'attn_k.weight', 'BF16', [5120, 1024])
    add.call(b + 'attn_v.weight', 'BF16', [5120, 1024])
    add.call(b + 'attn_output.weight', 'Q8_0', [6144, 5120])
    add.call(b + 'attn_q_norm.weight', 'F32', [256])
    add.call(b + 'attn_k_norm.weight', 'F32', [256])
    add.call(b + 'ffn_gate.weight', 'Q8_0', [5120, 17408])
    add.call(b + 'ffn_up.weight', 'Q8_0', [5120, 17408])
    add.call(b + 'ffn_down.weight', 'Q8_0', [17408, 5120])
    add.call(b + 'nextn.eh_proj.weight', 'BF16', [10240, 5120])
    add.call(b + 'nextn.enorm.weight', 'F32', [5120])
    add.call(b + 'nextn.hnorm.weight', 'F32', [5120])
    add.call(b + 'nextn.shared_head_norm.weight', 'F32', [5120])
    add.call('output_norm.weight', 'F32', [5120])
    add.call('output.weight', 'BF16', [5120, 248320])
    FakeModel.new(meta, tensors, 'fake.gguf')
  end

  def generic_labels(graph, ops)
    kernels = graph.instance_variable_get(:@prompt_kernels)
    ops.map do |kernel, _groups, args|
      kernel.zero? ? "op#{args.first}" : (kernels&.key(kernel)&.first || 'projection')
    end
  end

  def prompt_labels(graph)
    kernels = graph.instance_variable_get(:@prompt_kernels)
    graph.instance_variable_get(:@prompt_dispatches).map do |op|
      kernels&.key(op[0])&.first || "kernel#{op[0]}"
    end
  end

  def prompt_opcodes(graph)
    rows = graph.instance_variable_get(:@prompt_params).unpack('L*').each_slice(16).map(&:first)
    fused = graph.instance_variable_get(:@prompt_dispatches).flat_map do |kernel, params, _, _|
      kernel.zero? ? params.unpack('L16').first : []
    end
    rows + fused
  end

  def prompt_words(op)
    op[1].unpack('L16')
  end

  def chat_prompt(messages, tools = [], choice = 'auto', sampling:, kwargs: {})
    chat = Citron::Chat.new(messages, tools, choice, architecture: 'qwen35', template_kwargs: kwargs)
    chat.prompt(sampling).b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)
  end

  def test_recurrent_decode_uses_silu_gate_and_no_qwen4_fusion
    graph = Citron::Qwen35.new(fake_model, [0], 8192, batch: 1, checkpoints: false)
    ops = graph.instance_variable_get(:@dispatches)
    labels = ops.each_index.map { |i| graph.dispatch_label(i) }
    assert_includes labels, 'qwen4_delta_scalar'
    assert_includes labels, 'qwen35_ssm_gate_q8'
    refute_includes labels, 'decode_op_3'
    refute_includes labels, 'qwen4_ssm_gate_q8'
    refute_includes labels, 'qwen4_recurrent_pack'
    kernels = graph.instance_variable_get(:@prompt_kernels)
    names = kernels.keys.map(&:first)
    assert_includes names, 'qwen35_ssm_gate_q8'
    refute_includes names, 'qwen4_ssm_gate_q8'
    refute_includes names, 'qwen4_recurrent_pack'
    refute_includes names, 'qwen35_delta_input'
  end

  def test_fused_projection_dest_and_quantized_buffer_are_distinct
    graph = Citron::Qwen35.new(fake_model, [0], 8192, batch: 1, checkpoints: false)
    ops = graph.instance_variable_get(:@dispatches)
    weights = graph.instance_variable_get(:@weights)
    offsets = weights.transform_values { |o, t, _| [o, t.name] }
    qkvz = ops.find { |kernel, _, args| kernel.zero? && args.first == 1 }[2][1]
    projections = ops.select { |kernel, _, args| kernel >= Citron::Graph::KERNELS.size && args[3] == 5120 }
    qkv = projections.find { |_, _, args| args[4] == offsets.fetch('blk.0.attn_qkv.weight').first }
    gate = projections.find { |_, _, args| args[4] == offsets.fetch('blk.0.attn_gate.weight').first }
    assert_equal qkvz, qkv[2][2]
    assert_equal qkvz + 10240, gate[2][2]
    refute_equal qkv[2][2], qkv[2][1]
    refute_equal gate[2][2], gate[2][1]
    assert_equal 16384, qkv[2][9]
    assert_equal 16384, gate[2][9]
  end

  def test_head_output_projection_allocates_logits_vector
    graph = Citron::Qwen35.new(fake_model, [], 8192, logits: true, greedy: false, candidates: 0, batch: 1)
    ops = graph.instance_variable_get(:@dispatches)
    labels = generic_labels(graph, ops)
    assert_equal ['qwen35_norm_pack_scalar', 'projection'], labels
    projection = ops.find { |kernel, _, args| kernel >= Citron::Graph::KERNELS.size && args[2] == graph.output }
    assert_equal 248320, graph.instance_variable_get(:@output_size)
    assert_equal projection[2][2], graph.output
    refute_equal projection[2][2], projection[2][1]
    assert_equal graph.instance_variable_get(:@words), graph.output + 248320
  end

  def test_recurrent_prompt_projects_separate_qkv_gate_and_alpha_beta
    graph = Citron::Qwen35.new(fake_model, [0], 8192, batch: 768, checkpoints: false)
    dispatches = graph.instance_variable_get(:@prompt_dispatches)
    labels = prompt_labels(graph)
    assert_includes labels, 'qwen4_dense_wmma256'
    assert_includes labels, 'qwen4_dense_wmma_fused128'
    assert_includes labels, 'qwen4_projection_prompt'
    assert_includes labels, 'qwen4_delta_wave'
    assert_includes labels, 'qwen35_ssm_gate_q8'
    refute_includes labels, 'qwen4_dense_wmma'
    refute_includes labels, 'qwen4_ssm_gate_q8'
    refute_includes labels, 'qwen4_recurrent_pack'
    refute_includes labels, 'qwen35_delta_input'

    fused = dispatches.select { |op| labels[dispatches.index(op)] == 'qwen4_dense_wmma_fused128' }
    assert_equal 1, fused.size
    assert_equal 136, fused.first[2]
    assert_equal 6, fused.first[3]
    words = prompt_words(fused.first)
    assert_equal [5120, 17408], [words[3], words[9]]

    dense = dispatches.select { |op| labels[dispatches.index(op)] == 'qwen4_dense_wmma256' }
    dense_5120 = dense.select { |op| prompt_words(op)[3] == 5120 }
    assert_equal [80, 48], dense_5120.map { |op| op[2] }
    assert_equal [16384, 16384], dense_5120.map { |op| prompt_words(op)[9] }
    assert_equal [3, 3], dense_5120.map { |op| op[3] }

    alpha_beta = dispatches.select do |op|
      labels[dispatches.index(op)] == 'qwen4_projection_prompt' &&
        prompt_words(op)[3] == 5120 && prompt_words(op)[9] == 48
    end
    assert_equal 2, alpha_beta.size
    assert_equal [6, 6], alpha_beta.map { |op| op[2] }
    assert_equal [48, 48], alpha_beta.map { |op| op[3] }

    wave = dispatches.select { |op| labels[dispatches.index(op)] == 'qwen4_delta_wave' }
    assert_equal 1, wave.size
    assert_equal 3072, wave.first[2]
    assert_equal 1, wave.first[3]
    words = prompt_words(wave.first)
    assert_equal [16, 48, 768], words[4, 3]
  end

  def test_aligned_tail_projections_use_16_token_scalar_tiles
    model = fake_model
    graph64 = Citron::Qwen35PromptGraph.new(model, [0], 8192, batch: 64, prompt_tokens: 619,
                                            prompt_cache_layer: nil, checkpoints: false)
    labels64 = prompt_labels(graph64)
    assert_equal 1, labels64.count('qwen4_projection_fused16')
    assert_equal 6, labels64.count('qwen4_projection_prompt')
    refute_includes labels64, 'qwen4_projection32_prompt'
    refute_includes labels64, 'qwen4_dense_wmma'
    fused = graph64.instance_variable_get(:@prompt_dispatches).find do |op|
      labels64[graph64.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_projection_fused16'
    end
    assert_equal [4352, 4], [fused[2], fused[3]]
    assert_equal [5120, 17408], [prompt_words(fused)[3], prompt_words(fused)[9]]
    scalar = graph64.instance_variable_get(:@prompt_dispatches).select do |op|
      labels64[graph64.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_projection_prompt'
    end
    assert_equal [4] * 6, scalar.map { |op| op[3] }
    assert_equal [1280, 768, 6, 6, 640, 640], scalar.map { |op| op[2] }

    graph128 = Citron::Qwen35PromptGraph.new(model, [0], 8192, batch: 128, prompt_tokens: 619,
                                             prompt_cache_layer: nil, checkpoints: false)
    labels128 = prompt_labels(graph128)
    assert_equal 1, labels128.count('qwen4_projection_fused16')
    assert_equal 6, labels128.count('qwen4_projection_prompt')
    refute_includes labels128, 'qwen4_dense_wmma'
    fused128 = graph128.instance_variable_get(:@prompt_dispatches).find do |op|
      labels128[graph128.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_projection_fused16'
    end
    assert_equal [2176, 8], [fused128[2], fused128[3]]
    scalar128 = graph128.instance_variable_get(:@prompt_dispatches).select do |op|
      labels128[graph128.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_projection_prompt'
    end
    assert_equal [8] * 6, scalar128.map { |op| op[3] }
  end

  def test_small_aligned_tails_use_16_token_scalar_tiles
    model = fake_model
    graph16 = Citron::Qwen35PromptGraph.new(model, [0], 8192, batch: 16, prompt_tokens: 619,
                                            prompt_cache_layer: nil, checkpoints: false)
    labels16 = prompt_labels(graph16)
    assert_equal 4, labels16.count('qwen4_projection_prompt')
    assert_equal 1, labels16.count('qwen4_projection_fused16')
    assert_equal 2, labels16.count('tile_prompt')
    scalar16 = graph16.instance_variable_get(:@prompt_dispatches).select do |op|
      labels16[graph16.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_projection_prompt'
    end
    assert_equal [1] * 4, scalar16.map { |op| op[3] }
    assert_equal [1280, 768, 640, 640], scalar16.map { |op| op[2] }
    fused16 = graph16.instance_variable_get(:@prompt_dispatches).find do |op|
      labels16[graph16.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_projection_fused16'
    end
    assert_equal [4352, 1], [fused16[2], fused16[3]]

    graph32 = Citron::Qwen35PromptGraph.new(model, [0], 8192, batch: 32, prompt_tokens: 619,
                                            prompt_cache_layer: nil, checkpoints: false)
    labels32 = prompt_labels(graph32)
    assert_equal 4, labels32.count('qwen4_projection_prompt')
    assert_equal 1, labels32.count('qwen4_projection_fused16')
    assert_equal 2, labels32.count('tile_prompt')
    scalar32 = graph32.instance_variable_get(:@prompt_dispatches).select do |op|
      labels32[graph32.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_projection_prompt'
    end
    assert_equal [2] * 4, scalar32.map { |op| op[3] }
    fused32 = graph32.instance_variable_get(:@prompt_dispatches).find do |op|
      labels32[graph32.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_projection_fused16'
    end
    assert_equal [4352, 2], [fused32[2], fused32[3]]
  end

  def test_coalesced_scalar_tail_uses_16_token_tiles
    model = fake_model
    expected = {
      96 => ['qwen4_projection_prompt', [6] * 6, [1280, 768, 6, 6, 640, 640]],
      160 => ['qwen4_projection_prompt20', [8] * 4, [640, 384, 320, 320]],
      192 => ['qwen4_projection_prompt24', [8] * 4, [640, 384, 320, 320]],
      224 => ['qwen4_projection32_prompt', [7] * 4, [1280, 384, 320, 320]],
    }
    expected.each do |width, (kernel, tile_counts, expected_grids)|
      graph = Citron::Qwen35CompletionGraph.new(model, [0], 8192, batch: 768, prompt_tokens: width,
                                                 prompt_cache_layer: nil, checkpoints: false, dynamic_tails: true)
      entry = graph.instance_variable_get(:@tails).fetch(20)
      assert_equal width, entry.first
      labels = entry.last.map do |op|
        graph.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
      end
      assert_equal 1, labels.count('qwen4_projection_fused16')
      scalar = entry.last.select do |op|
        graph.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == kernel
      end
      assert_equal tile_counts, scalar.map { |op| op[3] }
      assert_equal expected_grids, scalar.map { |op| op[2] }
      if kernel != 'qwen4_projection_prompt'
        other = entry.last.select do |op|
          graph.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_projection_prompt'
        end
        assert_equal 2, other.size
        assert_equal [width / 16] * 2, other.map { |op| op[3] }
        assert_equal [6, 6], other.map { |op| op[2] }
      end
      fused = entry.last.find do |op|
        graph.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_projection_fused16'
      end
      assert_equal [2176, width / 16], [fused[2], fused[3]]
    end
  end

  def test_non_multiple_tail_widths_use_partial_window_tiles
    model = fake_model
    graph11 = Citron::Qwen35CompletionGraph.new(model, [0], 8192, batch: 512, prompt_tokens: 619,
                                                prompt_cache_layer: nil, checkpoints: false)
    tails11 = graph11.instance_variable_get(:@tails)
    entry11 = tails11.fetch(21)
    assert_equal 11, entry11.first
    labels11 = entry11.last.map do |op|
      graph11.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 5, labels11.count('qwen4_verify11')
    exact11 = entry11.last.select do |op|
      graph11.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_verify11'
    end
    assert_equal [1] * 5, exact11.map { |op| op[3] }
    assert_equal [2560, 1536, 1280, 4352, 1280], exact11.map { |op| op[2] }
    assert_equal [11] * 5, exact11.map { |op| prompt_words(op)[14] }

    graph5 = Citron::Qwen35CompletionGraph.new(model, [0], 8192, batch: 512, prompt_tokens: 165,
                                               prompt_cache_layer: nil, checkpoints: false)
    entry5 = graph5.instance_variable_get(:@tails).fetch(21)
    assert_equal 5, entry5.first
    labels5 = entry5.last.map do |op|
      graph5.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 5, labels5.count('qwen4_verify_partial')
    partial5 = entry5.last.select do |op|
      graph5.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_verify_partial'
    end
    assert_equal [1] * 5, partial5.map { |op| op[3] }
    assert_equal [2560, 1536, 1280, 4352, 1280], partial5.map { |op| op[2] }
    assert_equal [5] * 5, partial5.map { |op| prompt_words(op)[14] }

    graph20 = Citron::Qwen35CompletionGraph.new(model, [0], 8192, batch: 512, prompt_tokens: 532,
                                                prompt_cache_layer: nil, checkpoints: false)
    entry20 = graph20.instance_variable_get(:@tails).fetch(21)
    assert_equal 20, entry20.first
    labels20 = entry20.last.map do |op|
      graph20.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 5, labels20.count('qwen4_verify20')
    exact20 = entry20.last.select do |op|
      graph20.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_verify20'
    end
    assert_equal [1] * 5, exact20.map { |op| op[3] }
    assert_equal [2560, 1536, 1280, 4352, 1280], exact20.map { |op| op[2] }
    assert_equal [20] * 5, exact20.map { |op| prompt_words(op)[14] }

    graph24 = Citron::Qwen35CompletionGraph.new(model, [0], 8192, batch: 512, prompt_tokens: 536,
                                                prompt_cache_layer: nil, checkpoints: false)
    entry24 = graph24.instance_variable_get(:@tails).fetch(21)
    assert_equal 24, entry24.first
    labels24 = entry24.last.map do |op|
      graph24.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 7, labels24.count('tile_prompt')
    refute_includes labels24, 'qwen4_verify_partial32'
    tiles24 = entry24.last.select do |op|
      graph24.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'tile_prompt'
    end
    assert_equal [3] * 7, tiles24.map { |op| op[3] }
    assert_equal [2560, 1536, 12, 12, 1280, 4352, 1280], tiles24.map { |op| op[2] }
  end

  def test_half_plane_prompt_tails_use_partial_window_tiles
    model = fake_model
    graph11 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 512, prompt_tokens: 619,
                                                 prompt_cache_layer: nil, checkpoints: false)
    entry11 = graph11.instance_variable_get(:@tails).fetch(21)
    labels11 = entry11.last.map do |op|
      graph11.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 3, labels11.count('qwen4_verify_partial16')
    partial11 = entry11.last.select do |op|
      graph11.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_verify_partial16'
    end
    assert_equal [11] * 3, partial11.map { |op| prompt_words(op)[14] }
    assert_equal 3, labels11.count('qwen4_verify11')
    exact11 = entry11.last.select do |op|
      graph11.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_verify11'
    end
    assert_equal [11] * 3, exact11.map { |op| prompt_words(op)[14] }

    graph5 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 512, prompt_tokens: 165,
                                                prompt_cache_layer: nil, checkpoints: false)
    entry5 = graph5.instance_variable_get(:@tails).fetch(21)
    labels5 = entry5.last.map do |op|
      graph5.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 6, labels5.count('qwen4_verify_partial')
    partial5 = entry5.last.select do |op|
      graph5.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_verify_partial'
    end
    assert_equal [5] * 6, partial5.map { |op| prompt_words(op)[14] }

    graph20 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 512, prompt_tokens: 532,
                                                 prompt_cache_layer: nil, checkpoints: false)
    entry20 = graph20.instance_variable_get(:@tails).fetch(21)
    labels20 = entry20.last.map do |op|
      graph20.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 3, labels20.count('qwen4_verify_partial32')
    partial20 = entry20.last.select do |op|
      graph20.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_verify_partial32'
    end
    assert_equal [20] * 3, partial20.map { |op| prompt_words(op)[14] }
    assert_equal 3, labels20.count('qwen4_verify20')
    exact20 = entry20.last.select do |op|
      graph20.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_verify20'
    end
    assert_equal [20] * 3, exact20.map { |op| prompt_words(op)[14] }

    graph24 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 512, prompt_tokens: 536,
                                                 prompt_cache_layer: nil, checkpoints: false)
    entry24 = graph24.instance_variable_get(:@tails).fetch(21)
    labels24 = entry24.last.map do |op|
      graph24.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 6, labels24.count('tile_prompt')
    refute_includes labels24, 'qwen4_verify_partial32'
  end

  def test_full_attention_half_planes_prompt32_for_aligned_batch
    graph = Citron::Qwen35.new(fake_model, [3], 8192, batch: 64, checkpoints: false)
    labels = prompt_labels(graph)
    assert_equal 3, labels.count('qwen4_half_planes_prompt32')
    assert_equal 6, labels.count('qwen4_transpose_input')
    refute_includes labels, 'qwen4_half_planes_prompt'
    dispatches = graph.instance_variable_get(:@prompt_dispatches)
    planes = dispatches.select { |op| labels[dispatches.index(op)] == 'qwen4_half_planes_prompt32' }
    assert_equal [1536, 128, 128], planes.map { |op| op[2] }
    assert_equal [2, 2, 2], planes.map { |op| op[3] }
    assert_equal [12288, 1024, 1024], planes.map { |op| prompt_words(op)[9] }
  end

  def test_full_attention_half_planes_wmma_for_wide_batches
    graph = Citron::Qwen35.new(fake_model, [3], 8192, batch: 768, checkpoints: false)
    labels = prompt_labels(graph)
    assert_equal 3, labels.count('qwen4_half_planes_wmma128')
    refute_includes labels, 'qwen4_half_planes_prompt32'
    refute_includes labels, 'qwen4_transpose_input'
    dispatches = graph.instance_variable_get(:@prompt_dispatches)
    planes = dispatches.select { |op| labels[dispatches.index(op)] == 'qwen4_half_planes_wmma128' }
    assert_equal [96, 8, 8], planes.map { |op| op[2] }
    assert_equal [6, 6, 6], planes.map { |op| op[3] }
    assert_equal [12288, 1024, 1024], planes.map { |op| prompt_words(op)[9] }

    graph256 = Citron::Qwen35.new(fake_model, [3], 8192, batch: 256, checkpoints: false)
    labels256 = prompt_labels(graph256)
    assert_equal 3, labels256.count('qwen4_half_planes_wmma256')
    planes256 = graph256.instance_variable_get(:@prompt_dispatches).select do |op|
      labels256[graph256.instance_variable_get(:@prompt_dispatches).index(op)] == 'qwen4_half_planes_wmma256'
    end
    assert_equal [96, 8, 8], planes256.map { |op| op[2] }
    assert_equal [1, 1, 1], planes256.map { |op| op[3] }
  end

  def test_full_attention_uses_base_cache_and_matrix_prompt_path
    graph = Citron::Qwen35.new(fake_model, [3], 8192, batch: 32, checkpoints: false)
    assert_equal [0, graph.position, 8192], graph.send(:attention_selection, 0)
    assert_equal false, graph.instance_variable_get(:@sparse)
    kv = graph.instance_variable_get(:@kv_layout)
    assert_equal 2, kv.size
    assert_equal [288, 288], kv.map { |_, stride, _| stride }
    assert_equal [1, 1], kv.map { |_, _, ratio| ratio }
    assert graph.instance_variable_get(:@matrix_partials).any?
    labels = prompt_labels(graph)
    assert_includes labels, 'prompt_attention'
    assert_includes labels, 'decode_qwen4_prompt'
    refute_includes labels, 'qwen4_sparse_tiles'
    refute_includes labels, 'qwen4_attention_prompt'
    opcodes = prompt_opcodes(graph)
    assert_includes opcodes, 14
    assert_includes opcodes, 13
    assert_includes opcodes, 6
    assert_includes opcodes, 5
    refute_includes opcodes, 7
  end

  def test_cache_only_last_layer_keeps_kv_writes_and_drops_attention_and_ffn
    model = fake_model
    graph = Citron::Qwen35PromptGraph.new(model, [63], 8192, batch: 32, prompt_tokens: 98,
                                          prompt_cache_layer: 63, checkpoints: false)
    sequence = graph.instance_variable_get(:@cache_only_prompt)
    assert sequence
    assert_equal 7, sequence.size
    labels = generic_labels(graph, sequence)
    assert_equal 2, labels.count('op6')
    assert_equal 1, labels.count('op5')
    refute_includes labels, 'op7'
    refute_includes labels, 'op13'
    refute sequence.any? { |kernel, _, _| kernel == 1 }
    unused = graph.instance_variable_get(:@unused_prompt_queries)
    assert_equal 1, unused.size
    refute sequence.any? { |kernel, _, args| kernel.zero? && args.first == 5 && unused.include?(args[1]) }
    refute sequence.any? { |kernel, _, args| kernel >= Citron::Graph::KERNELS.size && unused.include?(args[2]) }
    weights = graph.instance_variable_get(:@weights)
    offsets = weights.transform_values { |o, t, _| [o, t.name] }
    attn_k = offsets.fetch('blk.63.attn_k.weight').first
    attn_v = offsets.fetch('blk.63.attn_v.weight').first
    attn_q = offsets.fetch('blk.63.attn_q.weight').first
    projections = sequence.select { |kernel, _, args| kernel >= Citron::Graph::KERNELS.size && args[3] == 5120 }
    assert_equal 2, projections.size
    assert_equal [attn_k, attn_v], projections.map { |_, _, args| args[4] }
    refute_includes projections.map { |_, _, args| args[4] }, attn_q

    prompt_labels = prompt_labels(graph)
    assert_equal 2, prompt_labels.count('tile_prompt')
    assert_equal 4, prompt_labels.count('decode_qwen4_prompt')
    assert_equal 1, prompt_labels.count('prepare_prompt')
    refute_includes prompt_labels, 'prompt_attention'
    refute_includes prompt_labels, 'qwen4_dense_wmma'
    fused = graph.instance_variable_get(:@prompt_dispatches).select { |kernel, _, _, _| kernel.zero? }
    assert_empty fused
    assert_equal ['op0', 'projection', 'op5', 'op6'], labels.uniq
    refute_includes labels, 'op13'
    refute_includes labels, 'op14'
  end

  def test_tail_modes_for_cached_qwen35_widths
    assert_equal [[16, 20], [8, 25], [4, 26], [2, 27]], Citron::Qwen35PromptGraph.tail_modes(32, 98)
    assert_equal [[512, 28], [128, 20], [64, 25], [32, 14], [16, 27], [8, 21], [4, 29], [2, 26]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 4095)
    verifier_modes = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 24]
    [32, 768].each do |batch|
      modes = Citron::Qwen35PromptGraph.tail_modes(batch, 4095)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_equal slots.uniq, slots
      assert_empty slots & [Citron::Compute::SAVE_STATE, Citron::Compute::LOAD_STATE, *verifier_modes]
    end
  end

  def test_dynamic_tail_modes_for_cli_remainders
    assert_equal [[13, 21]], Citron::Qwen35PromptGraph.tail_modes(32, 13, dynamic: true)
    assert_equal [[20, 21]], Citron::Qwen35PromptGraph.tail_modes(32, 20, dynamic: true)
    assert_equal [[160, 20], [10, 21]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 170, dynamic: true)
    assert_equal [[608, 20], [12, 21]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 620, dynamic: true)
    assert_equal [[608, 20]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 608, dynamic: true)
    assert_equal [[640, 20]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 640, dynamic: true)
    assert_equal [[704, 20]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 704, dynamic: true)
    assert_equal [[736, 20]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 736, dynamic: true)
    assert_equal [[96, 20]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 96, dynamic: true)
    assert_equal [[192, 20]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 192, dynamic: true)
    assert_equal [[256, 20], [64, 30], [32, 14], [24, 21]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 312, dynamic: true)
    assert_equal [[672, 20], [28, 21]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 700, dynamic: true)
    assert_equal [[256, 20], [64, 30], [32, 14]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 288, dynamic: true)
    assert_equal [[512, 20], [64, 30], [32, 14]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 544, dynamic: true)
    assert_equal [[512, 20], [64, 30], [32, 14]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 576, dynamic: true)
    assert_equal [[672, 20]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 672, dynamic: true)
    assert_equal [[16, 20], [8, 25], [4, 26], [2, 27]],
                 Citron::Qwen35PromptGraph.tail_modes(32, 13)
  end

  def test_128_aligned_tail_uses_partial_dense_wmma256
    graph = Citron::Qwen35CompletionGraph.new(fake_model, [0], 8192, batch: 768, prompt_tokens: 640,
                                               prompt_cache_layer: nil, checkpoints: false, dynamic_tails: true)
    entry = graph.instance_variable_get(:@tails).fetch(20)
    assert_equal 640, entry.first
    labels = entry.last.map do |op|
      graph.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 4, labels.count('qwen4_dense_wmma256_partial')
    assert_equal 1, labels.count('qwen4_dense_wmma_fused128')
    assert_equal 2, labels.count('qwen4_projection_prompt')
    refute_includes labels, 'qwen4_dense_wmma'
    partial = entry.last.select do |op|
      graph.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_dense_wmma256_partial'
    end
    assert_equal [80, 48, 40, 40], partial.map { |op| op[2] }
    assert_equal [3, 3, 3, 3], partial.map { |op| op[3] }
    assert_equal [640] * 4, partial.map { |op| prompt_words(op)[10] }
  end

  def test_coalesced_tail_uses_partial_wmma_kernels
    model = fake_model
    graph608 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 768, prompt_tokens: 608,
                                                  prompt_cache_layer: nil, checkpoints: false, dynamic_tails: true)
    entry608 = graph608.instance_variable_get(:@tails).fetch(20)
    assert_equal 608, entry608.first
    labels608 = entry608.last.map do |op|
      graph608.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 2, labels608.count('qwen4_dense_wmma256_partial')
    assert_equal 1, labels608.count('qwen4_dense_wmma_fused128_partial')
    assert_equal 3, labels608.count('qwen4_half_planes_wmma128_partial')
    assert_includes labels608, 'prompt_attention'
    dense608 = entry608.last.select do |op|
      graph608.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_dense_wmma256_partial'
    end
    assert_equal [40, 40], dense608.map { |op| op[2] }
    assert_equal [3, 3], dense608.map { |op| op[3] }
    assert_equal [608] * 2, dense608.map { |op| prompt_words(op)[10] }
    fused608 = entry608.last.find do |op|
      graph608.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_dense_wmma_fused128_partial'
    end
    assert_equal [136, 5], [fused608[2], fused608[3]]
    assert_equal 608, prompt_words(fused608)[10]
    planes608 = entry608.last.select do |op|
      graph608.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_half_planes_wmma128_partial'
    end
    assert_equal [96, 8, 8], planes608.map { |op| op[2] }
    assert_equal [5, 5, 5], planes608.map { |op| op[3] }
    assert_equal [608] * 3, planes608.map { |op| prompt_words(op)[10] }

    graph736 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 768, prompt_tokens: 736,
                                                  prompt_cache_layer: nil, checkpoints: false, dynamic_tails: true)
    entry736 = graph736.instance_variable_get(:@tails).fetch(20)
    assert_equal 736, entry736.first
    labels736 = entry736.last.map do |op|
      graph736.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 2, labels736.count('qwen4_dense_wmma256_partial')
    assert_equal 1, labels736.count('qwen4_dense_wmma_fused128_partial')
    assert_equal 1, labels736.count('qwen4_half_planes_wmma256_partial')
    assert_equal 2, labels736.count('qwen4_half_planes_wmma128_partial')

    graph4064 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 4096, prompt_tokens: 32736,
                                                   prompt_cache_layer: nil, checkpoints: false, dynamic_tails: true)
    tails4064 = graph4064.instance_variable_get(:@tails)
    assert_equal [20, 25, 26, 27], tails4064.keys
    assert_equal [4064, 3968, 1024, 256], tails4064.values.map(&:first)
    entry4064 = tails4064.fetch(20)
    assert_equal 4064, entry4064.first
    labels4064 = entry4064.last.map do |op|
      graph4064.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_equal 2, labels4064.count('qwen4_dense_wmma256_partial')
    assert_equal 1, labels4064.count('qwen4_dense_wmma_fused128_partial')
    assert_equal 3, labels4064.count('qwen4_half_planes_wmma256_partial')
    planes4064 = entry4064.last.select do |op|
      graph4064.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first == 'qwen4_half_planes_wmma256_partial'
    end
    assert_equal [96, 8, 8], planes4064.map { |op| op[2] }
    assert_equal [16, 16, 16], planes4064.map { |op| op[3] }
    assert_equal [4064] * 3, planes4064.map { |op| prompt_words(op)[10] }
  end

  def test_cached_tail_modes_combine_progressive_and_dynamic_widths
    assert_equal [[16, 20], [13, 14], [8, 25], [4, 26], [2, 27]],
                 Citron::Qwen35PromptGraph.tail_modes(32, 13, dynamic: true, cached: true)
    assert_equal [[256, 25], [160, 28], [128, 20], [64, 30], [32, 14], [16, 27], [9, 31], [8, 21], [4, 29], [2, 26]],
                 Citron::Qwen35PromptGraph.tail_modes(512, 169, dynamic: true, cached: true)
    assert_equal [[256, 25], [128, 20], [96, 28], [64, 30], [32, 14], [16, 27], [11, 31], [8, 21], [4, 29], [2, 26]],
                 Citron::Qwen35PromptGraph.tail_modes(512, 619, dynamic: true, cached: true)
    assert_equal [[512, 28], [160, 30], [128, 20], [64, 25], [32, 14], [16, 27], [10, 31], [8, 21], [4, 29], [2, 26]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 170, dynamic: true, cached: true)
    assert_equal [[608, 30], [512, 28], [128, 20], [64, 25], [32, 14], [16, 27], [11, 31], [8, 21], [4, 29], [2, 26]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 619, dynamic: true, cached: true)
    assert_equal [[512, 28], [256, 30], [128, 20], [64, 25], [32, 14], [24, 31], [16, 27], [8, 21], [4, 29], [2, 26]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 312, dynamic: true, cached: true)
    assert_equal [[672, 30], [512, 28], [128, 20], [64, 25], [32, 14], [28, 31], [16, 27], [8, 21], [4, 29], [2, 26]],
                 Citron::Qwen35PromptGraph.tail_modes(768, 700, dynamic: true, cached: true)
    reserved = Citron::PromptGraph::ClassMethods::RESERVED_MODES
    [32, 512, 768].each do |batch|
      modes = Citron::Qwen35PromptGraph.tail_modes(batch, batch + 1, dynamic: true, cached: true)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_equal slots.uniq, slots
      assert_empty slots & reserved
      assert_empty slots & [Citron::Compute::SAVE_STATE, Citron::Compute::LOAD_STATE]
      assert slots.all? { |mode| mode.between?(2, 41) }
    end
  end

  def test_mtp_cached_tail_modes_include_draft_widths_and_dynamic_remainders
    assert_equal [[256, 25], [160, 28], [128, 20], [64, 30], [32, 14], [16, 27], [9, 31], [8, 21],
                  [7, 7], [6, 6], [5, 5], [4, 29], [3, 3], [2, 26], [1, 9]],
                 Citron::MtpPrefillGraph.tail_modes(512, 169, dynamic: true, cached: true)
    assert_equal [[256, 25], [128, 20], [96, 28], [64, 30], [32, 14], [16, 27], [11, 31], [8, 21],
                  [7, 7], [6, 6], [5, 5], [4, 29], [3, 3], [2, 26], [1, 9]],
                 Citron::MtpPrefillGraph.tail_modes(512, 619, dynamic: true, cached: true)
  end

  def test_dynamic_completion_graph_builds_full_tail_schedules
    model = fake_model
    graph32 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 32, prompt_tokens: 13,
                                                prompt_cache_layer: 63, checkpoints: false, dynamic_tails: true)
    tails32 = graph32.instance_variable_get(:@tails)
    assert_equal [21], tails32.keys
    assert_equal [13], tails32.values.map(&:first)
    full32 = graph32.instance_variable_get(:@full_tails)
    assert_equal [2, 3], full32.keys
    assert_equal [32, 13], full32.values.map(&:first)
    assert_equal 3, graph32.full_mode_for(13)

    graph768 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 768, prompt_tokens: 170,
                                                 prompt_cache_layer: 63, checkpoints: false, dynamic_tails: true)
    tails768 = graph768.instance_variable_get(:@tails)
    assert_equal [20, 21], tails768.keys
    assert_equal [160, 10], tails768.values.map(&:first)
    full768 = graph768.instance_variable_get(:@full_tails)
    assert_equal [2, 3, 4], full768.keys
    assert_equal [768, 160, 10], full768.values.map(&:first)
    assert_equal 4, graph768.full_mode_for(10)

    graph608 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 768, prompt_tokens: 608,
                                                  prompt_cache_layer: 63, checkpoints: false, dynamic_tails: true)
    tails608 = graph608.instance_variable_get(:@tails)
    assert_equal [20], tails608.keys
    assert_equal [608], tails608.values.map(&:first)
    full608 = graph608.instance_variable_get(:@full_tails)
    assert_equal [2, 3], full608.keys
    assert_equal [768, 608], full608.values.map(&:first)
    assert_equal 3, graph608.full_mode_for(608)

    graph312 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 768, prompt_tokens: 312,
                                                  prompt_cache_layer: 63, checkpoints: false, dynamic_tails: true)
    tails312 = graph312.instance_variable_get(:@tails)
    assert_equal [20, 30, 14, 21], tails312.keys
    assert_equal [256, 64, 32, 24], tails312.values.map(&:first)
    full312 = graph312.instance_variable_get(:@full_tails)
    assert_equal [2, 3, 4, 5, 6], full312.keys
    assert_equal [768, 256, 64, 32, 24], full312.values.map(&:first)
    assert_equal 6, graph312.full_mode_for(24)
  end

  def test_cached_dynamic_completion_graph_builds_combined_full_tail_schedules
    model = fake_model
    graph768 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 768, prompt_tokens: 170,
                                                 prompt_cache_layer: 63, checkpoints: false,
                                                 dynamic_tails: true, cached_tails: true)
    tails768 = graph768.instance_variable_get(:@tails)
    assert_equal [28, 30, 20, 25, 14, 27, 31, 21, 29, 26], tails768.keys
    assert_equal [512, 160, 128, 64, 32, 16, 10, 8, 4, 2], tails768.values.map(&:first)
    full768 = graph768.instance_variable_get(:@full_tails)
    assert_equal [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], full768.keys
    assert_equal [768, 512, 160, 128, 64, 32, 16, 10, 8, 4, 2], full768.values.map(&:first)
    assert_equal 9, graph768.full_mode_for(10)
    assert_equal 12, graph768.full_mode_for(2)

    graph512 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 512, prompt_tokens: 169,
                                                 prompt_cache_layer: 63, checkpoints: false,
                                                 dynamic_tails: true, cached_tails: true)
    tails512 = graph512.instance_variable_get(:@tails)
    assert_equal [25, 28, 20, 30, 14, 27, 31, 21, 29, 26], tails512.keys
    assert_equal [256, 160, 128, 64, 32, 16, 9, 8, 4, 2], tails512.values.map(&:first)
    assert_equal 9, graph512.full_mode_for(9)
  end

  def test_completion_graph_builds_tail_schedules_for_cached_widths
    model = fake_model
    graph32 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 32, prompt_tokens: 98,
                                                prompt_cache_layer: 63, checkpoints: false)
    tails32 = graph32.instance_variable_get(:@tails)
    assert_equal [20, 25, 26, 27], tails32.keys
    assert_equal [16, 8, 4, 2], tails32.values.map(&:first)
    full32 = graph32.instance_variable_get(:@full_tails)
    assert_equal [2, 3, 4, 5, 6], full32.keys
    assert_equal [32, 16, 8, 4, 2], full32.values.map(&:first)
    assert_equal 2, graph32.full_mode_for(32)
    assert_equal 5, graph32.full_mode_for(4)
    assert_equal 6, graph32.full_mode_for(2)

    graph768 = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 768, prompt_tokens: 4095,
                                                 prompt_cache_layer: 63, checkpoints: false)
    tails768 = graph768.instance_variable_get(:@tails)
    assert_equal [28, 20, 25, 14, 27, 21, 29, 26], tails768.keys
    assert_equal [512, 128, 64, 32, 16, 8, 4, 2], tails768.values.map(&:first)
    full768 = graph768.instance_variable_get(:@full_tails)
    assert_equal [2, 3, 4, 5, 6, 7, 8, 9, 10], full768.keys
    assert_equal [768, 512, 128, 64, 32, 16, 8, 4, 2], full768.values.map(&:first)
    assert_equal 2, graph768.full_mode_for(768)
    assert_equal 9, graph768.full_mode_for(4)
    assert_equal 10, graph768.full_mode_for(2)
  end

  def test_completion_graph_full_tail_schedules_keep_last_layer_attention_and_ffn
    model = fake_model
    graph = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 32, prompt_tokens: 98,
                                              prompt_cache_layer: 63, checkpoints: false)
    cache_only = graph.instance_variable_get(:@tails).fetch(26).last
    full = graph.instance_variable_get(:@full_tails).fetch(5).last
    cache_labels = generic_labels(graph, cache_only)
    full_labels = generic_labels(graph, full)
    refute_includes cache_labels, 'attention_tile_prompt'
    assert_includes full_labels, 'attention_tile_prompt'
    assert_includes full_labels, 'decode_qwen4_prompt'
    assert_includes full_labels, 'qwen4_verify4'
  end

  def test_verifier_graph_saves_pre_batch_history_and_verifies_rows
    graph = Citron::Qwen35VerifierGraph.new(fake_model, [0], 8192, batch: 32, checkpoints: false)
    verify = graph.instance_variable_get(:@verify)
    assert_equal [8, 7, 6, 5, 4, 3, 2], verify.keys
    labels2 = verify[2][2].map do |op|
      kernels = graph.instance_variable_get(:@prompt_kernels)
      kernels&.key(op[0])&.first || "kernel#{op[0]}"
    end
    assert_includes labels2, 'qwen35_delta_input'
    assert_includes labels2, 'qwen35_verify_delta'

    delta_input = verify[2][2].find { |op| op[0] == graph.instance_variable_get(:@prompt_kernels).fetch(['qwen35_delta_input', nil, nil]) }
    assert delta_input
    words = delta_input[1].unpack('L16')
    assert_equal 40, delta_input[2]
    assert_equal 2, words[5]
    assert_equal 30720, words[15]

    saved = graph.instance_variable_get(:@prefix_states).values.first
    assert_equal 30720, graph.instance_variable_get(:@strides).fetch(saved)
    assert_equal 1, graph.instance_variable_get(:@recurrent_commits).size
    commit = graph.instance_variable_get(:@commit_kernel)
    assert_equal 'qwen35_delta_commit', graph.instance_variable_get(:@prompt_kernels).key(commit)&.first
    assert graph.active_weight_bytes > 0
  end

  def test_verifier_head_graph_builds_verify_widths
    graph = Citron::Qwen35VerifierGraph.new(fake_model, [], 8192, batch: 8, logits: true, checkpoints: false)
    assert_equal 248320, graph.vocab_size
    assert graph.raw_logits
    assert_equal [8, 7, 6, 5, 4, 3, 2], graph.instance_variable_get(:@verify).keys
  end

  def test_qwen35_scalar_norm_fuses_verification_rows
    model = fake_model
    graph = Citron::Qwen35VerifierGraph.new(model, [63], 8192, batch: 8, prompt_tokens: 98,
                                            prompt_cache_layer: 63, checkpoints: false, mtp: true)
    verify = graph.instance_variable_get(:@verify)
    labels4 = verify[4][2].map do |op|
      graph.instance_variable_get(:@prompt_kernels)&.key(op[0])&.first || "kernel#{op[0]}"
    end
    refute_includes labels4, 'qwen35_norm_scalar'
    assert_includes labels4, 'qwen35_norm_pack_scalar'
    assert_includes labels4, 'decode_qwen4_prompt'
    assert_includes labels4, 'prepare_prompt'
  end

  def test_qwen35_yarn_rope_scaling_params
    opts = {rope_scaling_type: 'yarn', rope_scale: 4.0, yarn_orig_ctx: 262144,
            yarn_ext_factor: 1.0, yarn_attn_factor: 1.0, yarn_beta_slow: 1.0, yarn_beta_fast: 32.0}
    graph = Citron::Qwen35.new(fake_model, [3], 8192, batch: 1, checkpoints: false, rope_options: opts)
    op = graph.instance_variable_get(:@dispatches).find { |kernel, _, args| kernel == 0 && args.first == 5 }
    assert op
    words = op[2]
    assert_in_delta 0.25, [words[10]].pack('L<').unpack('e')[0], 1e-6
    assert_in_delta 1.0, [words[11]].pack('L<').unpack('e')[0], 1e-6
    assert_in_delta 1.0 + 0.1 * Math.log(4.0), [words[12]].pack('L<').unpack('e')[0], 1e-6
    assert_equal 14 | (22 << 8), words[13]
    assert_equal 0, words[14]
    assert_equal 0, words[15]
  end

  def test_qwen35_default_rope_params_are_plain
    graph = Citron::Qwen35.new(fake_model, [3], 8192, batch: 1, checkpoints: false)
    op = graph.instance_variable_get(:@dispatches).find { |kernel, _, args| kernel == 0 && args.first == 5 }
    assert op
    words = op[2]
    assert_in_delta 1.0, [words[10]].pack('L<').unpack('e')[0], 1e-6
    assert_in_delta 0.0, [words[11]].pack('L<').unpack('e')[0], 1e-6
    assert_in_delta 1.0, [words[12]].pack('L<').unpack('e')[0], 1e-6
  end

  def test_qwen35_rope_scaling_metadata_is_read
    base = fake_model
    meta = base.metadata.merge(
      'qwen35.rope.scaling.type' => 'yarn',
      'qwen35.rope.scaling.factor' => 4.0,
      'qwen35.rope.scaling.original_context_length' => 262144,
      'qwen35.rope.scaling.yarn_ext_factor' => 1.0,
      'qwen35.rope.scaling.yarn_attn_factor' => 1.0,
      'qwen35.rope.scaling.yarn_beta_fast' => 32.0,
      'qwen35.rope.scaling.yarn_beta_slow' => 1.0
    )
    model = FakeModel.new(meta, base.tensors, base.path)
    graph = Citron::Qwen35.new(model, [3], 8192, batch: 1, checkpoints: false)
    op = graph.instance_variable_get(:@dispatches).find { |kernel, _, args| kernel == 0 && args.first == 5 }
    assert op
    words = op[2]
    assert_in_delta 0.25, [words[10]].pack('L<').unpack('e')[0], 1e-6
    assert_in_delta 1.0, [words[11]].pack('L<').unpack('e')[0], 1e-6
    assert_in_delta 1.0 + 0.1 * Math.log(4.0), [words[12]].pack('L<').unpack('e')[0], 1e-6
    assert_equal 14 | (22 << 8), words[13]
  end

  def test_plain_embedding_gathers_single_shard_rows
    Tempfile.create('qwen35-emb') do |file|
      file.write("\0" * (34 * 4))
      file.flush
      tensor = FakeTensor.new('token_embd.weight', 'Q8_0', [32, 4], 0)
      model = FakeModel.new({}, { 'token_embd.weight' => tensor }, file.path)
      embedding = Citron::Qwen35Embedding.new(model)
      assert_equal 32, embedding.width
      assert_equal 4, embedding.vocab
      assert_equal "\0" * (2 * 32 * 4), embedding.tokens([0, 1])
      assert_nil embedding.checkpoint
      assert_nil embedding.restore([])
      assert_nil embedding.advance_history(0)
      embedding.close
    end
  end

  def test_qwen35_chat_template_default_and_thinking_modes
    xhigh = Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35')
    instruction = Citron::Sampling.qwen35_instructions('xhigh')
    expected = "<|im_start|>system\n#{instruction}<|im_end|>\n" \
               "<|im_start|>user\nHi<|im_end|>\n" \
               "<|im_start|>assistant\n<think>\n"
    assert_equal expected, chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }], sampling: xhigh)

    off = Citron::Sampling.new(reasoning: 'off', architecture: 'qwen35')
    expected_off = "<|im_start|>user\nHi<|im_end|>\n" \
                   "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert_equal expected_off, chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }],
                                           sampling: xhigh, kwargs: { 'enable_thinking' => false })
    assert_equal expected_off, chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }], sampling: off)

    medium = Citron::Sampling.new(reasoning: 'medium', architecture: 'qwen35')
    expected_medium = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert_equal expected_medium, chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }], sampling: medium)

    low = Citron::Sampling.new(reasoning: 'low', architecture: 'qwen35')
    expected_low = "<|im_start|>system\n#{Citron::Sampling.qwen35_instructions('low')}<|im_end|>\n" \
                   "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert_equal expected_low, chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }], sampling: low)
  end

  def test_qwen35_chat_template_system_and_tools
    xhigh = Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35')
    instruction = Citron::Sampling.qwen35_instructions('xhigh')
    messages = [{ 'role' => 'system', 'content' => 'Use stock.' }, { 'role' => 'user', 'content' => '007' }]
    expected = "<|im_start|>system\n#{instruction}\n\nUse stock.<|im_end|>\n" \
               "<|im_start|>user\n007<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert_equal expected, chat_prompt(messages, sampling: xhigh)

    tool = { 'type' => 'function',
             'function' => { 'name' => 'stock',
                             'parameters' => { 'properties' => { 'sku' => { 'type' => 'string' } } } } }
    prompt = chat_prompt(messages, [tool], sampling: xhigh)
    assert_includes prompt, "<|im_start|>system\n#{instruction}\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    assert_includes prompt, JSON.generate(tool)
    assert_includes prompt, "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:"
    assert_includes prompt, "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format"
    assert_includes prompt, "\n\nUse stock.<|im_end|>\n<|im_start|>user\n007<|im_end|>\n<|im_start|>assistant\n<think>\n"
  end

  def test_qwen35_chat_template_tool_response_grouping_and_calls
    xhigh = Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35')
    call = { 'type' => 'function', 'function' => { 'name' => 'lookup', 'arguments' => '{}' } }
    messages = [
      { 'role' => 'user', 'content' => 'Look it up.' },
      { 'role' => 'assistant', 'content' => nil, 'reasoning_content' => 'thinking', 'tool_calls' => [call] },
      { 'role' => 'tool', 'content' => 'ready' }
    ]
    expected = "<|im_start|>assistant\n<think>\nthinking\n</think>\n\n" \
               "<tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>\n" \
               "<|im_start|>user\n<tool_response>\nready\n</tool_response><|im_end|>\n" \
               "<|im_start|>assistant\n<think>\n"
    prompt = chat_prompt(messages, sampling: xhigh)
    assert_includes prompt, expected

    second_call = { 'function' => { 'name' => 'lookup', 'arguments' => '' } }
    grouped = [
      { 'role' => 'user', 'content' => 'Look it up.' },
      { 'role' => 'assistant', 'content' => nil, 'tool_calls' => [call, second_call] },
      { 'role' => 'tool', 'content' => 'r1' },
      { 'role' => 'tool', 'content' => 'r2' }
    ]
    prompt = chat_prompt(grouped, sampling: xhigh)
    assert_includes prompt, "<tool_call>\n<function=lookup>\n</function>\n</tool_call>\n" \
                            "<tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>\n" \
                            "<|im_start|>user\n<tool_response>\nr1\n</tool_response>\n" \
                            "<tool_response>\nr2\n</tool_response><|im_end|>\n"
  end

  def test_qwen35_chat_template_preserve_thinking_and_multi_step_detection
    xhigh = Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35')
    messages = [
      { 'role' => 'user', 'content' => 'Hi' },
      { 'role' => 'assistant', 'content' => 'ok', 'reasoning_content' => 'secret' },
      { 'role' => 'user', 'content' => 'Again' }
    ]
    prompt = chat_prompt(messages, sampling: xhigh, kwargs: { 'preserve_thinking' => false })
    assert_includes prompt, "<|im_start|>assistant\nok<|im_end|>"
    refute_includes prompt, "<|im_start|>assistant\n<think>\nsecret"

    trailing = [
      { 'role' => 'user', 'content' => 'Hi' },
      { 'role' => 'assistant', 'content' => 'ok', 'reasoning_content' => 'secret' }
    ]
    prompt = chat_prompt(trailing, sampling: xhigh, kwargs: { 'preserve_thinking' => false })
    assert_includes prompt, "<|im_start|>assistant\n<think>\nsecret\n</think>\n\nok<|im_end|>"

    assert_raises(ArgumentError) do
      chat_prompt([{ 'role' => 'user', 'content' => '<tool_response>ready</tool_response>' }], sampling: xhigh)
    end
    assert_raises(ArgumentError) do
      chat_prompt([{ 'role' => 'tool', 'content' => 'ready' }], sampling: xhigh)
    end
    assert_raises(ArgumentError) do
      chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }, { 'role' => 'system', 'content' => 'x' }], sampling: xhigh)
    end
  end

  def test_qwen35_chat_template_rejects_bad_thinking_and_effort_settings
    xhigh = Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35')
    assert_raises(ArgumentError) do
      chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }], sampling: xhigh,
                  kwargs: { 'enable_thinking' => 'false' })
    end
    assert_raises(ArgumentError) do
      chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }], sampling: xhigh,
                  kwargs: { 'enable_thinking' => true, 'reasoning_effort' => 'high' })
    end
    prompt = chat_prompt([{ 'role' => 'user', 'content' => 'Hi' }], sampling: xhigh,
                         kwargs: { 'enable_thinking' => false, 'reasoning_effort' => 'high' })
    assert_equal "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", prompt
  end

  def test_qwen35_chat_template_images_and_vision_ids
    xhigh = Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35')
    messages = [{ 'role' => 'user',
                  'content' => [{ 'type' => 'text', 'text' => 'describe' },
                                { 'type' => 'image_url',
                                  'image_url' => { 'url' => 'data:image/png;base64,AAAA' } }] }]
    chat = Citron::Chat.new(messages, [], 'auto', architecture: 'qwen35')
    prompt = chat.prompt(xhigh).b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)
    assert_includes prompt, "describe<|vision_start|><|image_pad|><|vision_end|>"
    assert_equal 1, chat.images.size
    assert_equal 3, chat.images.first.bytesize

    prompt = chat_prompt(messages, sampling: xhigh, kwargs: { 'add_vision_id' => true })
    assert_includes prompt, "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
  end

  def test_qwen35_prefill_batch_tuning
    model = fake_model
    assert_equal 32, Citron::Qwen35.prefill_batch(63, model: model, capacity: 4096)
    assert_equal 768, Citron::Qwen35.prefill_batch(64, model: model, capacity: 4096)
    assert_equal 768, Citron::Qwen35.prefill_batch(4096, model: model, capacity: 4096)
    assert_equal 768, Citron::Qwen35.prefill_batch(64, verifier: true, model: model, capacity: 4096)
    requantized = FakeModel.new(model.metadata.merge('general.file_type' => 15), model.tensors, model.path)
    assert_equal 32, Citron::Qwen35.prefill_batch(100, model: requantized, capacity: 4096)
    assert_equal 768, Citron::Qwen35.prefill_batch(4096, model: requantized, capacity: 4096)
    assert_raises(ArgumentError) { Citron::Qwen35.prefill_batch(100, model: model, looped: 'adapter') }
  end

  def test_qwen35_completion_workspace_threshold_uses_batch768_shared_scratch
    model = fake_model
    completion = Citron::Qwen35CompletionGraph.new(model, [63], 8192, batch: 768, prompt_tokens: 170,
                                                    prompt_cache_layer: 63, checkpoints: false, dynamic_tails: true)
    assert_operator completion.workspace_bytes.to_i, :>, 0
    verifier = Citron::Qwen35VerifierGraph.new(model, [63], 8192, batch: 768, checkpoints: false, mtp: true)
    assert_nil verifier.workspace_bytes
    mtp = Citron::MtpPrefillGraph.new(model, [64], 8192, batch: 768, prompt_tokens: 170,
                                      prompt_cache_layer: 64, logits: false, checkpoints: false, dynamic_tails: true)
    assert_nil mtp.workspace_bytes
  end

  def test_qwen35_sampling_efforts_defaults_and_prompt_formatting
    assert_equal %w[low medium xhigh], Citron::Sampling.efforts('qwen35')
    assert_equal %w[low medium xhigh], Citron::Sampling.caps_efforts('qwen35')
    assert_equal %w[off low medium xhigh], Citron::Sampling.allowed_efforts('qwen35')
    assert_equal 'xhigh', Citron::Sampling.default_effort('qwen35')
    assert_equal %w[minimal high max], Citron::Sampling.rejected_efforts('qwen35')
    assert_equal %w[minimal medium max], Citron::Sampling.rejected_efforts('qwen4exp')
    assert_equal %w[off low high xhigh], Citron::Sampling.efforts('qwen4exp')
    assert_equal %w[low high xhigh], Citron::Sampling.caps_efforts('qwen4exp')
    assert_equal %w[off low high xhigh], Citron::Sampling.allowed_efforts('qwen4exp')
    assert_equal 'high', Citron::Sampling.default_effort('qwen4exp')

    %w[off low medium xhigh].each do |effort|
      settings = Citron::Sampling.new(reasoning: effort, architecture: 'qwen35')
      assert_equal effort == 'off' ? 0.7 : 1.0, settings.temperature
      assert_equal effort == 'off' ? 0.80 : 0.95, settings.top_p
      assert_equal effort == 'off' ? 1.5 : 0.0, settings.presence_penalty
    end
    %w[high minimal max].each do |effort|
      assert_raises(ArgumentError) { Citron::Sampling.new(reasoning: effort, architecture: 'qwen35') }
    end

    plain = "hello\n"
    xhigh = Citron::Sampling.for_prompt(plain, architecture: 'qwen35')
    assert_equal 'xhigh', xhigh.reasoning
    assert_equal "<|im_start|>system\n#{Citron::Sampling.qwen35_instructions('xhigh')}<|im_end|>\n" \
                 "<|im_start|>user\nhello\n<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 xhigh.format_prompt(plain)
    off = Citron::Sampling.for_prompt(plain, reasoning: 'off', architecture: 'qwen35')
    assert_equal "<|im_start|>user\nhello\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 off.format_prompt(plain)
    medium = Citron::Sampling.new(reasoning: 'medium', architecture: 'qwen35')
    assert_equal "<|im_start|>user\nhello\n<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 medium.format_prompt(plain)
    low = Citron::Sampling.new(reasoning: 'low', architecture: 'qwen35')
    assert_equal "<|im_start|>system\n#{Citron::Sampling.qwen35_instructions('low')}<|im_end|>\n" \
                 "<|im_start|>user\nhello\n<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 low.format_prompt(plain)
  end

  def test_qwen35_sampling_formats_raw_chat_prompt_system_header
    xhigh_instruction = Citron::Sampling.qwen35_instructions('xhigh')
    raw = "<|im_start|>system\n#{xhigh_instruction}\n\nUse stock.<|im_end|>\n" \
          "<|im_start|>user\nHi<|im_end|>\n"
    low = Citron::Sampling.new(reasoning: 'low', architecture: 'qwen35')
    assert_equal "<|im_start|>system\n#{Citron::Sampling.qwen35_instructions('low')}\n\nUse stock.<|im_end|>\n" \
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 low.format_prompt(raw)
    off = Citron::Sampling.new(reasoning: 'off', architecture: 'qwen35')
    assert_equal "<|im_start|>system\nUse stock.<|im_end|>\n" \
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 off.format_prompt(raw)

    empty_system = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
    assert_equal "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 off.format_prompt(empty_system)
    xhigh = Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35')
    assert_equal "<|im_start|>system\n#{xhigh_instruction}<|im_end|>\n" \
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 xhigh.format_prompt(empty_system)

    no_system = "<|im_start|>user\nHi<|im_end|>\n"
    assert_equal "<|im_start|>system\n#{xhigh_instruction}<|im_end|>\n" \
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 xhigh.format_prompt(no_system)
  end

  def test_qwen35_mtp_normalizes_last_trunk_layer_and_skips_cache_only_prompt
    model = fake_model
    graph = Citron::Qwen35PromptGraph.new(model, [63], 8192, batch: 32, prompt_tokens: 98,
                                          prompt_cache_layer: 63, checkpoints: false, mtp: true)
    assert graph.hidden_output
    labels = generic_labels(graph, graph.instance_variable_get(:@dispatches))
    norm_labels = labels.select { |label| label.start_with?('qwen35_norm_') }
    assert_operator norm_labels.size, :>=, 3
    assert_includes norm_labels, 'qwen35_norm_pack_scalar'
    assert_includes norm_labels, 'qwen35_norm_scalar'
    assert_includes labels, 'op6'
    assert_includes labels, 'op13'
    assert_equal graph.instance_variable_get(:@dispatches), graph.send(:prompt_operations)
  end

  def test_qwen35_ordinary_last_layer_crops_prompt_to_kv_and_head_normalizes
    model = fake_model
    prompt = Citron::Qwen35PromptGraph.new(model, [63], 8192, batch: 32, prompt_tokens: 98,
                                           prompt_cache_layer: 63, checkpoints: false)
    sequence = prompt.instance_variable_get(:@cache_only_prompt)
    assert sequence
    assert_equal sequence, prompt.send(:prompt_operations)
    refute prompt.hidden_output
    head = Citron::Qwen35.new(model, [], 8192, logits: true, greedy: false, candidates: 0, batch: 1)
    labels = generic_labels(head, head.instance_variable_get(:@dispatches))
    assert_equal ['qwen35_norm_pack_scalar', 'projection'], labels
  end

  def test_qwen35_mtp_head_graph_uses_normalized_input_without_norm
    model = fake_model
    graph = Citron::Qwen35.new(model, [], 8192, logits: true, greedy: false, candidates: 0, batch: 1, mtp: true)
    ops = graph.instance_variable_get(:@dispatches)
    labels = generic_labels(graph, ops)
    assert_equal ['projection', 'projection'], labels
    assert_equal 248320, graph.output_size
    projection = ops.find { |kernel, _, _| kernel >= Citron::Graph::KERNELS.size }
    assert_equal graph.output, projection[2][2]
  end

  def test_qwen35_mtp_verifier_graph_normalizes_last_layer_and_outputs_hidden_rows
    model = fake_model
    graph = Citron::Qwen35VerifierGraph.new(model, [63], 8192, batch: 32, checkpoints: false, mtp: true)
    assert graph.hidden_output
    labels = generic_labels(graph, graph.instance_variable_get(:@dispatches))
    assert_includes labels, 'qwen35_norm_pack_scalar'
    assert_includes labels, 'qwen35_norm_scalar'
    assert_includes labels, 'op13'
    calls = []
    Citron::Compute.stub(:output, ->(_ctx, offset, bytes) { calls << [offset, bytes] }) do
      graph.send(:record_aux_outputs, :ctx, 4)
    end
    assert_equal [[graph.output * 4, 4 * graph.emb * 4]], calls
  end

  def test_qwen35_mtp_block_graph_concatenates_normed_inputs_and_uses_shared_head
    model = fake_model
    graph = Citron::MtpGraph.new(model, [64], 8192, batch: 1, logits: true, candidates: 10, checkpoints: false)
    ops = graph.instance_variable_get(:@dispatches)
    labels = generic_labels(graph, ops)
    assert_includes labels, 'op46'
    assert_includes labels, 'qwen35_norm_scalar'
    assert_includes labels, 'qwen35_norm_pack_scalar'
    assert_includes labels, 'op4'
    assert_includes labels, 'op6'
    assert_includes labels, 'op13'
    assert_equal 20, graph.output_size
    assert graph.h_nextn
    ranges = graph.send(:extra_transfer_ranges)
    assert_equal 1, ranges.size
    assert_equal graph.h_nextn, ranges.first.first
    assert_equal 5120, ranges.first.last
    calls = []
    Citron::Compute.stub(:output, ->(_ctx, offset, bytes) { calls << [offset, bytes] }) do
      graph.send(:record_aux_outputs, :ctx, 1)
    end
    assert_equal [[graph.h_nextn * 4, graph.emb * 4]], calls
    weights = graph.instance_variable_get(:@weights)
    names = weights.values.map { |_,t,_| t.name }
    assert_includes names, 'blk.64.nextn.eh_proj.weight'
    assert_includes names, 'blk.64.nextn.hnorm.weight'
    assert_includes names, 'blk.64.nextn.enorm.weight'
    assert_includes names, 'blk.64.nextn.shared_head_norm.weight'
    assert_includes names, 'output.weight'
    assert graph.h_input
  end

  def test_qwen35_mtp_prefill_graph_keeps_kv_writes_and_has_short_tail_widths
    model = fake_model
    graph = Citron::MtpPrefillGraph.new(model, [64], 8192, batch: 512, prompt_tokens: 311,
                                        prompt_cache_layer: 64, logits: false, checkpoints: false)
    sequence = graph.instance_variable_get(:@cache_only_prompt)
    assert sequence
    labels = generic_labels(graph, sequence)
    assert_equal 2, labels.count('op6')
    assert_includes labels, 'op46'
    refute_includes labels, 'op1'
    refute_includes labels, 'op7'
    refute_includes labels, 'op13'
    tails = graph.instance_variable_get(:@tails)
    widths = tails.values.map(&:first)
    assert_includes widths, 1
    assert_includes widths, 2
    assert_includes widths, 8
    assert_equal 9, tails.find { |_, entry| entry.first == 1 }&.first
    assert_nil graph.instance_variable_get(:@full_tails)

    dynamic = Citron::MtpPrefillGraph.new(model, [64], 8192, batch: 32, prompt_tokens: 13,
                                           prompt_cache_layer: 64, logits: false, checkpoints: false,
                                           dynamic_tails: true)
    dynamic_tails = dynamic.instance_variable_get(:@tails)
    assert_equal [13, 8, 7, 6, 5, 4, 3, 2, 1], dynamic_tails.values.map(&:first)
    assert_equal 21, dynamic_tails.find { |_, entry| entry.first == 13 }&.first
  end

  def test_qwen35_mtp_validation_and_width
    model = fake_model
    assert_equal 1, Citron::ModelSupport.meta(model, 'nextn_predict_layers')
    assert_raises(ArgumentError) { Citron::PromptCache.new(nil, nil, 32768, mtp: true, mtp_width: 9) }
    assert_raises(ArgumentError) { Citron::PromptCache.new(nil, nil, 32768, mtp_width: 4) }
    assert_raises(ArgumentError) { Citron::PromptCache.new(nil, nil, 32768, mtp: true, draft: 'x') }
    cache = Citron::PromptCache.new(nil, nil, 32768, mtp: true)
    assert_equal 5, cache.instance_variable_get(:@mtp_width)
    cache.close
  end

  def test_qwen35_generation_temperature_starts_after_think_newline
    sampling = Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35', reasoning_temperature: 0.2)
    tokens = { '<think>' => [100], "\n" => [101], '</think>' => [102] }
    Citron::Vocab.stub(:tokens, ->(_vocab, text) { tokens.fetch(text) }) do
      assert_equal 0.2, sampling.for_generation(:vocab, [100, 101]).temperature
      assert_equal 0.2, sampling.for_generation(:vocab, [100]).temperature
      assert_equal 1.0, sampling.for_generation(:vocab, [102, 101]).temperature
      assert_equal 1.0, sampling.for_generation(:vocab, [101]).temperature
    end
  end

  def test_last_prompt_head_links_final_lane_and_uploads_extra_inputs
    model = fake_model
    sampling = Citron::Sampling.new(reasoning: 'off', architecture: 'qwen35', temperature: 0, top_k: 1, presence_penalty: 1.0)
    graph = Citron::Qwen35.new(model, [], 8192, logits: true, greedy: false, candidates: 0, sampling: sampling,
                               batch: 1, checkpoints: false)
    calls = []
    Citron::Compute.stub(:rebegin_prompt, ->(_ctx) { 0 }) do
      Citron::Compute.stub(:check, ->(_status) { }) do
        Citron::Compute.stub(:link, ->(*args) { calls << [:link, *args] }) do
          Citron::Compute.stub(:inputs, ->(_ctx, ranges) { calls << [:inputs, ranges] }) do
            Citron::Compute.stub(:record_grid, ->(*args) { calls << [:grid, *args] }) do
              Citron::Compute.stub(:record_grid_unjoined, ->(*args) { calls << [:grid_unjoined, *args] }) do
                Citron::Compute.stub(:output, ->(*args) { calls << [:output, *args] }) do
                  Citron::Compute.stub(:finish, ->(_ctx) { 0 }) do
                    graph.record_last_prompt_head(:head_ctx, [:trunk_ctx, 1234], 3)
                  end
                end
              end
            end
          end
        end
      end
    end
    link = calls.find { |call| call.first == :link }
    assert_equal [:link, :head_ctx, :trunk_ctx, graph.input*4, (1234 + 3*graph.emb)*4, graph.emb*4], link
    inputs = calls.find { |call| call.first == :inputs }[1]
    assert_equal [[graph.position*4, 4], [graph.instance_variable_get(:@penalty_input)*4, Citron::Sampling::HISTORY*4]], inputs
    assert_equal [:output, :head_ctx, graph.output*4, graph.output_size*4], calls.find { |call| call.first == :output }
    assert_equal [:grid, :head_ctx, 0, graph.instance_variable_get(:@dispatches).last[2].pack('L16'), 1, 1, 1], calls.find { |call| call.first == :grid && call[3].unpack1('L') == 42 }
    assert_equal 3, calls.count { |call| call.first == :grid || call.first == :grid_unjoined }
  end

  def test_dflash2_adaptive_default_for_qwen4_and_qwen35
    qwen4 = Struct.new(:metadata).new({'general.architecture'=>'qwen4exp'})
    qwen35 = Struct.new(:metadata).new({'general.architecture'=>'qwen35'})
    assert Citron::ModelSupport.dflash2_adaptive_default?(qwen4, 63)
    refute Citron::ModelSupport.dflash2_adaptive_default?(qwen4, 64)
    refute Citron::ModelSupport.dflash2_adaptive_default?(qwen4, 256)
    assert Citron::ModelSupport.dflash2_adaptive_default?(qwen4, 257)
    assert Citron::ModelSupport.dflash2_adaptive_default?(qwen35, 64)
  end
end
