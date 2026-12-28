require_relative 'generation'
require_relative 'mtp'
require_relative 'speculative'

module Citron
  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  class PromptCache
    SPACING = 8192
    MAX_CHECKPOINTS = 32
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes)
    attr_reader :cached_tokens

    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192, images: nil, mtp: false, mtp_width: nil, rope_options: nil)
      @images = images
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @rope_options = rope_options || {}
      ModelSupport.validate_rope_options(@rope_options)
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      raise ArgumentError, '--mtp and --draft cannot be combined' if mtp && draft
      raise ArgumentError, '--mtp-width requires --mtp' if mtp_width && !mtp
      raise ArgumentError, '--mtp-width must be between 2 and 8' if mtp && !(mtp_width || 5).between?(2,8)
      @model, @vocab, @capacity, @draft, @gpu_index, @mtp, @mtp_width = model, vocab, capacity, draft, gpu_index, mtp, mtp_width || 5
    end

    def close
      @parked.clear
      release_graph
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      @checkpoints = {}
    end

    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, &emit)
      sampling = sampling.for_generation(@vocab, ids)
      fused = limit.positive? && (!@drafter || @mtp)
      boundary = fused ? ids.size : ids.size - 1
      bind(sampling, fused ? ids.size : ids.size - 1)
      position = select_session(key,ids,boundary,reuse)
      unless position == @target.position
        target_state, draft_state = @checkpoints[position]
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints.delete_if { |n,_| n > position }
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      history = sampling.penalties? ? ids.last(Sampling::HISTORY+1)[0...-1] : nil
      logits = nil
      final_width = nil
      if fused && @target.position == boundary
        logits = @checkpoints[boundary]&.last
        raise 'missing cached prompt logits' unless logits
      end
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING].min
        if @drafter && !@mtp && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos), final_full: fused && stop == boundary) do |first,n|
          timings&.advance_prompt(n)
          final_width = n if fused && first+n == boundary
          next unless @drafter
          if @mtp
            @drafter.process_prefill_batch(first, ids.slice(first,n), @target.hidden_rows(n))
          else
            offset = [stop-2048-first,0].max
            retained = [n-2048,0].max
            (offset...n).step(32) do |i|
              @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
            end
          end
        end
        if fused && stop == boundary
          logits = @target.last_prompt_logits(final_width, ids.last, penalty_history: history)
          checkpoint(stop, logits: logits, staged_snapshot: stop % SPACING != 0)
        else
          checkpoint(stop)
        end
      end
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      if fused
        logits ||= @checkpoints[boundary]&.last
        raise 'missing prompt logits' unless logits
        token = sampling.sample(logits,rng)
        timings&.finish_prompt
        if @drafter
          adaptive = sampling.greedy_throughout? && ModelSupport.dflash2_adaptive_default?(@model, ids.size) ? DFlash2::AdaptiveWindow.new : nil
          width = @mtp ? @mtp_width : 8
          confidence = @mtp ? 0.0 : 0.35
          Speculative.decode(@target,@drafter,@vocab,token,limit,@capacity,width,sampling,rng,
                             Random.new(seed ^ 0x85ebca6b),confidence,adaptive,&emit)
        else
          limit.times do |i|
            break if Vocab.eog?(@vocab,token)
            yield token
            sampling = sampling.after_token(token)
            token = sampling.sample(@target.step(token),rng) if i+1 < limit
          end
        end
      else
        if @mtp
          @drafter.process_last_prompt(boundary, ids.last)
          row = @target.step(ids.last)
          @drafter.set_pending(@target.hidden_rows(1))
        else
          row = @target.step(ids.last)
          @drafter.inject(boundary,1,defer:true) if @drafter
        end
        token = sampling.sample(row,rng)
        timings&.finish_prompt
        if @drafter
          adaptive = sampling.greedy_throughout? && ModelSupport.dflash2_adaptive_default?(@model, ids.size) ? DFlash2::AdaptiveWindow.new : nil
          width = @mtp ? @mtp_width : 8
          confidence = @mtp ? 0.0 : 0.35
          Speculative.decode(@target,@drafter,@vocab,token,limit,@capacity,width,sampling,rng,
                             Random.new(seed ^ 0x85ebca6b),confidence,adaptive,&emit)
        else
          limit.times do |i|
            break if Vocab.eog?(@vocab,token)
            yield token
            sampling = sampling.after_token(token)
            token = sampling.sample(@target.step(token),rng) if i+1 < limit
          end
        end
      end
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    end

    private

    def bind(sampling,prompt_tokens)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      tokens = ModelSupport.qwen35?(@model) ? prompt_tokens : @capacity
      batch = ModelSupport.prefill_batch(tokens, model: @model, capacity: @capacity, verifier: !!@draft || @mtp, looped: @looped)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      key = [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty,@mtp,@mtp_width,@rope_options]
      return if key == @configuration
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      dynamic_tails = ModelSupport.qwen35?(@model)
      if @mtp
        Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                           taps:[],batch:batch,ordinary:false,looped:@looped,device_features:true,lifetime:@lifetime,
                           prompt_tokens:prompt_tokens,mtp:true,dynamic_tails:dynamic_tails,cached_tails:true,rope_options:@rope_options) do |target|
          @target = target
          target.images = @images if @images
          @drafter = MtpDrafter.new(@model,@capacity,batch,prompt_tokens,gpu_index:@gpu_index,lifetime:@lifetime,
                                    width:@mtp_width,images:@images,parent:target.parent_context,candidates:candidates,
                                    dynamic_tails:dynamic_tails,cached_tails:true,rope_options:@rope_options)
        end
      else
        draft = DraftGraph.new(@draft,8,target:@model) if @draft
        Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                           taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                           lifetime:@lifetime,prompt_tokens:prompt_tokens,dynamic_tails:dynamic_tails,cached_tails:true,rope_options:@rope_options) do |target|
          @target = target
          target.images = @images if @images
          draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
        end
      end
      @configuration = key
    end

    def reusable(tokens, checkpoints, ids, boundary)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      return n if n == tokens.size
      checkpoints.keys.select { |pos| pos <= n }.max || 0
    end

    def select_session(key, ids, boundary, reuse)
      live = @target.tokens
      active = reuse && key == @key ? reusable(live,@checkpoints,ids,boundary) : 0
      best = nil
      position = active
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          n = reusable(entry.tokens,entry.checkpoints,ids,boundary)
          next if key.nil? && n*4 < entry.tokens.size
          best, position = entry, n if n > position
        end
      end
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        park unless key && key == @key
        @target.transfer_kv(position,best.kv)
        @target.tokens.replace(best.tokens.first(position))
        target_state,draft_state = if position == best.tokens.size
                                     [best.target,best.draft]
                                   else
                                     best.checkpoints.fetch(position)
                                   end
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints = best.checkpoints.select { |n,_| n <= position }
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        @checkpoints = {}
      end
      position
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def trim_parked(count, reserved_bytes)
      @parked.shift while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > @budget
      @parked.delete_if { |entry| entry.key == @key } if @key
      points = @checkpoints.dup
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      staged = points.select { |_,point| point[0]&.first == :staged }
      if staged.any?
        states = @target.staged_state
        staged.each { |_,point| point[0] = [states,point[0].last] }
      end
      target_snapshot = @target.snapshot
      draft_snapshot = @drafter&.snapshot
      @parked << Parked.new(@key,tokens.dup,@target.transfer_kv(tokens.size),target_snapshot,
                            draft_snapshot,points,bytes)
    end

    def checkpoint(position, logits: nil, staged_snapshot: false)
      @checkpoints.delete_if { |n,_| n % SPACING != 0 }
      bytes = state_bytes
      return if bytes > @budget
      @checkpoints.shift while !@checkpoints.empty? &&
        (@checkpoints.size >= MAX_CHECKPOINTS || (@checkpoints.size+1)*bytes + parked_bytes > @budget)
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      snapshot = @target.snapshot(staged: staged_snapshot)
      draft_snapshot = @drafter&.snapshot
      @checkpoints[position] = [snapshot,draft_snapshot,logits]
    end
  end
end
