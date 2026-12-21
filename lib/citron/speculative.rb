require_relative 'dflash2'

module Citron
  # Shared speculative round loop: a drafter proposes tokens, the target
  # verifier checks them, and the drafter updates its state after commit.
  module Speculative
    def self.decode(v, drafter, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, confidence, adaptive)
      rounds = emitted = proposed = accepted = 0
      elapsed = Hash.new(0.0)
      emit = lambda do |id|
        break false if Vocab.eog?(vocab,id)
        yield id
        emitted += 1
        emitted < limit
      end
      live = emit.call(anchor)
      while live
        sampling = sampling.after_token(anchor)
        pos = v.position
        if pos + width > capacity
          drafter.flush_injection if drafter.respond_to?(:flush_injection)
          old = anchor
          anchor = sampling.sample(v.step(old),rng)
          drafter.process_decode_token(pos, old, v.hidden_rows(1))
          live = emit.call(anchor)
          next
        end
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        round_start = t if adaptive
        proposals = drafter.propose(pos, anchor, width, sampling, draft_rng, confidence, adaptive)
        elapsed[:draft] += Process.clock_gettime(Process::CLOCK_MONOTONIC) - t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        block = [anchor] + proposals.map(&:first)
        rows = v.verify(block, minimum_keep: 1)
        good, next_id, sampling = DFlash2.accept(proposals, rows, sampling, rng)
        elapsed[:verify] += Process.clock_gettime(Process::CLOCK_MONOTONIC) - t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        v.commit(1 + good, defer: true)
        drafter.after_verify(pos, 1 + good, block, proposals.size, v.hidden_rows(block.size))
        elapsed[:commit] += Process.clock_gettime(Process::CLOCK_MONOTONIC) - t
        adaptive.observe(good, Process.clock_gettime(Process::CLOCK_MONOTONIC) - round_start) if adaptive
        rounds += 1
        accepted += good
        proposed += proposals.size
        proposals.first(good).each { |id,_| live = emit.call(id); break unless live }
        anchor = next_id
        live = emit.call(anchor) if live
      end
      [rounds, emitted, proposed, accepted, elapsed]
    end
  end
end
