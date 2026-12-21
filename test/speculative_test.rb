require 'minitest/autorun'
require_relative '../lib/citron/speculative'

class SpeculativeTest < Minitest::Test
  class FakeVerifier
    attr_reader :position, :committed
    def initialize(position, targets)
      @position, @targets = position, targets
      @committed = []
      @pending = nil
    end
    def verify(block, minimum_keep:)
      raise 'pending verification' if @pending
      raise 'invalid minimum prefix' unless minimum_keep.between?(0, block.size)
      @pending = [block, minimum_keep]
      block.map { |id| row(@targets.fetch(id)) }
    end
    def commit(count, defer:)
      raise 'no pending verification' unless @pending
      raise 'invalid accepted prefix' unless count.between?(@pending[1], @pending[0].size)
      @committed << count
      @position += count
      @pending = nil
    end
    def step(id)
      raise 'pending verification' if @pending
      @position += 1
      row(@targets.fetch(id))
    end
    def hidden_rows(width) = "\0" * (width * 4)
    private
    def row(id) = [id, 0.0].pack('L<e')
  end

  class FakeDrafter
    attr_reader :position, :proposals_calls, :after_calls, :decode_calls, :flush_calls
    def initialize(position, proposals)
      @position, @proposals = position, proposals
      @proposals_calls = []
      @after_calls = []
      @decode_calls = []
      @flush_calls = []
    end
    def flush_injection
      @flush_calls << true
      nil
    end
    def propose(pos, anchor, width, sampling, draft_rng, confidence, adaptive)
      @proposals_calls << [pos, anchor, width, confidence, adaptive]
      @proposals.map { |id| [id, {id => 1.0}] }
    end
    def after_verify(pos, accepted_count, block, proposals_size, hidden_rows)
      @after_calls << [pos, accepted_count, block, proposals_size, hidden_rows.bytesize]
      @position = pos + accepted_count
    end
    def process_decode_token(pos, anchor, hidden_rows)
      @decode_calls << [pos, anchor, hidden_rows.bytesize]
      @position = pos + 1
    end
  end

  class FakeAdaptive
    attr_reader :observed
    def initialize = @observed = []
    def choose(confidences, _cutoff) = confidences.size
    def observe(accepted, _seconds) = @observed << accepted
  end

  def setup
    @sampling = Citron::Sampling.new(temperature: 0, top_k: 1)
    @vocab = Object.new
  end

  def decode(v, drafter, anchor, limit, capacity, width, proposals, targets, adaptive = nil)
    emitted = []
    result = Citron::Speculative.decode(v, drafter, @vocab, anchor, limit, capacity, width, @sampling,
                                       Random.new(1), Random.new(2), 0.0, adaptive) { |id| emitted << id }
    [result, emitted]
  end

  def test_accepts_proposals_and_commits_the_accepted_prefix
    v = FakeVerifier.new(3, {1 => 2, 2 => 3, 3 => 4})
    drafter = FakeDrafter.new(3, [2, 3])
    Citron::Vocab.stub(:eog?, ->(_, _) { false }) do
      result, emitted = decode(v, drafter, 1, 4, 10, 4, [2, 3], nil)
      assert_equal [1, 4, 2, 2], result.first(4)
      assert_equal [1, 2, 3, 4], emitted
      assert_equal [3], v.committed
      assert_equal 6, v.position
      assert_equal 6, drafter.position
      assert_equal [[3, 3, [1, 2, 3], 2, 12]], drafter.after_calls
      assert_equal [[3, 1, 4, 0.0, nil]], drafter.proposals_calls
    end
  end

  def test_rejection_commits_accepted_prefix_and_emits_correction
    v = FakeVerifier.new(3, {1 => 2, 2 => 5, 3 => 4})
    drafter = FakeDrafter.new(3, [2, 3])
    Citron::Vocab.stub(:eog?, ->(_, _) { false }) do
      result, emitted = decode(v, drafter, 1, 3, 10, 4, [2, 3], nil)
      assert_equal [1, 3, 2, 1], result.first(4)
      assert_equal [1, 2, 5], emitted
      assert_equal [2], v.committed
      assert_equal 5, v.position
      assert_equal 5, drafter.position
      assert_equal [[3, 2, [1, 2, 3], 2, 12]], drafter.after_calls
    end
  end

  def test_capacity_edge_uses_scalar_decode_and_flushes_injection
    v = FakeVerifier.new(3, {1 => 2, 2 => 3})
    drafter = FakeDrafter.new(3, [2, 3])
    Citron::Vocab.stub(:eog?, ->(_, _) { false }) do
      result, emitted = decode(v, drafter, 1, 2, 4, 4, [2, 3], nil)
      assert_equal [0, 2, 0, 0], result.first(4)
      assert_equal [1, 2], emitted
      assert_empty v.committed
      assert_equal 4, v.position
      assert_equal 4, drafter.position
      assert_equal 1, drafter.flush_calls.size
      assert_equal [[3, 1, 4]], drafter.decode_calls
      assert_empty drafter.proposals_calls
    end
  end

  def test_adaptive_window_observes_accepted_count
    v = FakeVerifier.new(3, {1 => 2, 2 => 3, 3 => 4})
    drafter = FakeDrafter.new(3, [2, 3])
    adaptive = FakeAdaptive.new
    Citron::Vocab.stub(:eog?, ->(_, _) { false }) do
      decode(v, drafter, 1, 4, 10, 4, [2, 3], nil, adaptive)
      assert_equal [2], adaptive.observed
      assert_equal adaptive, drafter.proposals_calls.first.last
    end
  end

  def test_eog_anchor_stops_without_a_round
    v = FakeVerifier.new(3, {})
    drafter = FakeDrafter.new(3, [])
    Citron::Vocab.stub(:eog?, ->(_, id) { id == 1 }) do
      result, emitted = decode(v, drafter, 1, 4, 10, 4, [], nil)
      assert_equal [0, 0, 0, 0], result.first(4)
      assert_empty emitted
      assert_empty drafter.proposals_calls
      assert_empty v.committed
    end
  end
end
