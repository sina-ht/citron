require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot(staged: false) = staged ? [:staged, nil] : [position, nil]
    def staged_state = position
    def rewind(n,snapshot)
      states = snapshot&.first
      states = n if states == :staged
      raise 'wrong checkpoint' unless (states || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids, final_full: false)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data=nil)
      if data
        @rows = data.first(n)
      else
        @rows.first(n)
      end
    end
    def hidden_rows(n) = "\0" * (n * 4)
    def step(id)
      @tokens.concat([id])
      [id, 0.0].pack('L<e')
    end
    def last_prompt_logits(_width, id, penalty_history: nil)
      [id, 0.0].pack('L<e')
    end
    def images=(_)
      nil
    end
    def parent_context = nil
  end

  class MtpDraft
    attr_reader :position, :calls, :rewinds
    def initialize
      @position = 0
      @calls = []
      @rewinds = []
    end
    def flush_injection = nil
    def process_prefill_batch(pos, ids, hidden_rows)
      @calls << [:prefill, pos, ids, hidden_rows.bytesize]
      @position = pos + ids.size
    end
    def process_last_prompt(pos, id)
      @calls << [:last, pos, id]
      @position = pos + 1
    end
    def set_pending(hidden_rows)
      @calls << [:pending, hidden_rows.bytesize]
    end
    def snapshot = [@position, "\0" * 4]
    def rewind(snapshot)
      @rewinds << (snapshot ? snapshot[0] : 0)
      @position = snapshot ? snapshot[0] : 0
    end
    def state_bytes = 16
    def kv_bytes(n) = 8 * n
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def test_wide_prefill_uses_expert_geometry_not_display_name
    meta = {'general.file_type'=>23, 'general.name'=>'Bf16', 'qwen4exp.embedding_length'=>2048,
            'qwen4exp.expert_feed_forward_length'=>512, 'qwen4exp.expert_count'=>256, 'qwen4exp.expert_used_count'=>8}
    tensor = Struct.new(:type)
    model = Struct.new(:metadata,:tensors).new(meta, {'blk.0.ffn_gate_exps.weight'=>tensor.new('IQ2_XXS'),
                                                     'blk.0.ffn_down_exps.weight'=>tensor.new('IQ3_S')})
    assert_equal 768, Citron::Qwen4.prefill_batch(32767,model:model)
    assert_equal 4096, Citron::Qwen4.prefill_batch(32768,model:model)
    assert_equal 4096, Citron::Qwen4.prefill_batch(262144,model:model,verifier:true)
    assert_equal 128, Citron::Qwen4.prefill_batch(65536,model:model,looped:true)
    meta['qwen4exp.expert_count'] = 128
    assert_equal 512, Citron::Qwen4.prefill_batch(65536,model:model,verifier:true)
  end

  def test_stock_qwen4_short_prompt_batch_tuning
    model = Struct.new(:metadata,:tensors).new({'general.file_type'=>7}, {})
    assert_equal 32, Citron::Qwen4.prefill_batch(63,model:model)
    assert_equal 512, Citron::Qwen4.prefill_batch(64,model:model,verifier:true)
    assert_equal 256, Citron::Qwen4.prefill_batch(64,model:model)
    assert_equal 512, Citron::Qwen4.prefill_batch(181,model:model,verifier:true)
    assert_equal 256, Citron::Qwen4.prefill_batch(181,model:model)
    requantized = Struct.new(:metadata,:tensors).new({'general.file_type'=>15}, {})
    assert_equal 32, Citron::Qwen4.prefill_batch(181,model:requantized,verifier:true)
    assert_equal 32, Citron::Qwen4.prefill_batch(181,model:requantized)
  end

  def with_cache(sessions: 4, ram_mib: 8192)
    cache = Citron::PromptCache.new(nil,nil,32768,sessions:sessions,ram_mib:ram_mib)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache.close
  end

  def warm(cache, ids, key=nil, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key)
    cache.cached_tokens
  end

  def test_wide_cached_graph_keeps_large_tails_after_a_short_first_request
    [31,511,1025,3969].each do |tokens|
      modes = Citron::Qwen4PromptGraph.tail_modes(4096,tokens)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_includes widths, 3968
      assert_includes widths, 1024
      assert_includes widths, 256
      assert_equal slots.uniq, slots
      assert_empty slots & [Citron::Compute::SAVE_STATE,Citron::Compute::LOAD_STATE]
    end
  end

  def test_four_sessions_restore_exact_rows_and_evict_the_least_recently_used
    with_cache do |cache|
      %w[A B C D].each { |k| assert_equal 0,warm(cache,[1,k,3],k) }
      assert_equal 2,warm(cache,[1,'A',9],'A')
      assert_equal 0,warm(cache,[1,'E',3],'E')
      assert_equal 2,warm(cache,[1,'C',3],'C')
      assert_equal 0,warm(cache,[1,'B',3],'B')
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3],'A')
      assert_equal 2,warm(cache,[1,2,3,4],'A')
      assert_equal 0,warm(cache,[1,2,3],'B')
      assert_equal 0,warm(cache,[1,2,3],'A')
    end
  end

  def test_parked_sessions_share_one_host_budget
    with_cache(ram_mib:1) do |cache|
      ids = Array.new(27000,7)
      %w[A B C D].each { |key| assert_equal 0,warm(cache,ids,key) }
      assert_equal ids.size-1,warm(cache,ids,'C')
      assert_equal 0,warm(cache,ids,'A')
    end
  end

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end

  def test_mtp_greedy_binds_single_candidate
    cache = Citron::PromptCache.new(nil,nil,32768,mtp:true,mtp_width:4)
    draft = MtpDraft.new
    open_kwargs = draft_kwargs = nil
    open = ->(*, **kw, &ready) { open_kwargs = kw; ready.call(Target.new) }
    decode = ->(_v,_drafter,_vocab,anchor,_limit,_capacity,_width,_sampling,_rng,_draft_rng,_confidence,_adaptive, &blk) do
      blk.call(anchor)
    end
    sampling = Citron::Sampling.new(temperature:0, top_k:1)
    Citron::Qwen4Verifier.stub(:open, open) do
      Citron::MtpDrafter.stub(:new, ->(*, **kw) { draft_kwargs = kw; draft }) do
        Citron::Speculative.stub(:decode, decode) do
          cache.generate([1,2,3,4,5], 1, sampling:sampling, seed:1, reuse:true, key:nil) { |_| }
          assert_equal 1, open_kwargs[:candidates]
          assert_equal 1, draft_kwargs[:candidates]
          assert_nil open_kwargs[:dynamic_tails]
          assert_equal true, open_kwargs[:cached_tails]
          assert_nil draft_kwargs[:dynamic_tails]
          assert_equal true, draft_kwargs[:cached_tails]
        end
      end
    end
  ensure
    cache.close
  end

  def test_qwen35_cached_bind_passes_dynamic_and_cached_tails
    model = Struct.new(:metadata).new({'general.architecture'=>'qwen35','general.file_type'=>7})
    cache = Citron::PromptCache.new(model,nil,32768,mtp:true,mtp_width:4)
    draft = MtpDraft.new
    open_kwargs = draft_kwargs = nil
    open = ->(*, **kw, &ready) { open_kwargs = kw; ready.call(Target.new) }
    decode = ->(_v,_drafter,_vocab,anchor,_limit,_capacity,_width,_sampling,_rng,_draft_rng,_confidence,_adaptive, &blk) do
      blk.call(anchor)
    end
    sampling = Citron::Sampling.new(temperature:0, top_k:1)
    Citron::Qwen4Verifier.stub(:open, open) do
      Citron::MtpDrafter.stub(:new, ->(*, **kw) { draft_kwargs = kw; draft }) do
        Citron::Speculative.stub(:decode, decode) do
          cache.generate([1,2,3,4,5], 1, sampling:sampling, seed:1, reuse:true, key:nil) { |_| }
          assert_equal true, open_kwargs[:dynamic_tails]
          assert_equal true, open_kwargs[:cached_tails]
          assert_equal true, draft_kwargs[:dynamic_tails]
          assert_equal true, draft_kwargs[:cached_tails]
        end
      end
    end
  ensure
    cache.close
  end

  def test_mtp_bind_prefills_draft_and_reuses_checkpoint
    cache = Citron::PromptCache.new(nil,nil,32768,mtp:true,mtp_width:4)
    draft = MtpDraft.new
    open = ->(*, **, &ready) { ready.call(Target.new) }
    decode = ->(_v,_drafter,_vocab,anchor,_limit,_capacity,_width,_sampling,_rng,_draft_rng,_confidence,_adaptive, &blk) do
      blk.call(anchor)
    end
    Citron::Qwen4Verifier.stub(:open, open) do
      Citron::MtpDrafter.stub(:new, ->(*, **) { draft }) do
        Citron::Speculative.stub(:decode, decode) do
          ids = [1,2,3,4,5]
          emitted = []
          cache.generate(ids, 1, sampling:@sampling, seed:1, reuse:true, key:nil) { |id| emitted << id }
          assert_equal [5], emitted
          assert_equal [[:prefill, 0, [1,2,3,4,5], 20]], draft.calls
          assert_equal 5, draft.position
          emitted = []
          cache.generate(ids, 1, sampling:@sampling, seed:1, reuse:true, key:nil) { |id| emitted << id }
          assert_equal [5], emitted
          assert_equal [], draft.rewinds
          assert_equal [[:prefill, 0, [1,2,3,4,5], 20]], draft.calls
        end
      end
    end
  ensure
    cache.close
  end
end
