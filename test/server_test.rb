require 'minitest/autorun'
require 'stringio'
require_relative '../lib/citron/server'

class ServerTest < Minitest::Test
  Request = Struct.new(:path,:request_method,:body) do
    def [](name) = (name == 'content-type' ? 'application/json' : nil)
  end
  Response = Struct.new(:status,:body,:chunked) do
    def []=(key,value)
      (@headers ||= {})[key] = value
    end
  end

  def setup
    @server = Citron::Server.allocate
    @server.instance_variable_set(:@capacity, 128)
    @server.instance_variable_set(:@name, 'test-model')
    @server.instance_variable_set(:@reasoning, 'off')
    @server.instance_variable_set(:@seed, 1)
    @server.instance_variable_set(:@sampling_options, {})
    @server.instance_variable_set(:@slot, Mutex.new)
    @server.instance_variable_set(:@specials, [])
    @cache = Struct.new(:cached_tokens).new(0)
    @cache.define_singleton_method(:generate) { }
    @server.instance_variable_set(:@cache, @cache)
  end

  def request(data, path = '/v1/chat/completions', pieces: [])
    res = Response.new(200)
    req = Request.new(path, 'POST', JSON.generate(data))
    Citron::Vocab.stub(:tokens,[11,12]) do
      Citron::Vocab.stub(:piece, ->(_,i) { pieces.fetch(i) }) do
        generate = lambda do |ids, limit, timings:, sampling:, seed:, **, &emit|
          yield sampling, seed, limit if block_given?
          fresh = ids.size - @cache.cached_tokens - (limit.zero? ? 1 : 0)
          timings.start_prompt(fresh, @cache.cached_tokens)
          timings.advance_prompt(fresh) if fresh.positive?
          timings.finish_prompt
          pieces.each_index(&emit) unless limit.zero?
        end
        @cache.stub(:generate, generate) do
          @server.handle(req,res)
          if res.chunked
            io = StringIO.new
            res.body.call(io)
            res.body = io.string
          end
        end
      end
    end
    [res.status,res.body]
  end

  def test_request_overrides_server_defaults_for_one_turn
    @server.instance_variable_set(:@reasoning, 'low')
    @server.instance_variable_set(:@sampling_options, {temperature: 0.6, min_p: 0.1})
    @server.instance_variable_set(:@seed, 23)
    @server.instance_variable_set(:@max_output_tokens, 12)
    messages = [{role: 'user', content: 'Hi'}]
    overrides = {chat_template_kwargs: {enable_thinking: false}, temperature: 0, seed: 0, max_tokens: 24}
    [overrides, {}].each do |params|
      status, body = request({messages: messages}.merge(params), pieces: ['hello']) do |sampling, seed, limit|
        expected = params.empty? ? [0.6, 0.95, 23, 12] : [0.0, 0.80, 0, 24]
        assert_equal expected, [sampling.temperature, sampling.top_p, seed, limit]
        assert_equal 0.1, sampling.min_p
      end
      assert_equal 200, status
      field = params.empty? ? 'reasoning_content' : 'content'
      assert_equal 'hello', JSON.parse(body).dig('choices', 0, 'message', field)
    end
  end

  def test_stop_across_utf8_and_token_boundaries
    status, body = request({messages: [{role:'user',content:'Hi'}], stop:['STOP','END']},
                           pieces: ["\xe2".b,"\x82\xacST".b,'OP and more','unseen'])
    assert_equal 200,status
    reply = JSON.parse(body)
    assert_equal '€',reply.dig('choices',0,'message','content')
    assert_equal 'stop',reply.dig('choices',0,'finish_reason')
    assert_equal 3,reply.dig('usage','completion_tokens')
  end

  def test_chat_stream
    _, body = request({messages:[{role:'user',content:'Hi'}], max_completion_tokens:2,
                       stream:true, stream_options:{include_usage:true}}, pieces:%w[a b])
    frames = body.split("\n\n").map { |line| line.delete_prefix('data: ') }
    assert_equal '[DONE]',frames.pop
    frames.map! { |f| JSON.parse(f) }
    assert_equal ['assistant','a','b'], frames.take(3).map { |f| f.dig('choices',0,'delta').values.first }
    assert_equal 'length',frames[-2].dig('choices',0,'finish_reason')
    assert_equal 4,frames.last.dig('usage','total_tokens')
    assert_nil frames[1]['timings']
    assert_equal 2,frames[-2].dig('timings','predicted_n')
    assert_equal frames[-2]['timings'],frames.last['timings']
    assert_equal 1,frames.map { |f| f['id'] }.uniq.size
  end

  def test_usage_distinguishes_cached_tokens_from_total_input
    @cache.cached_tokens = 1
    _,body = request({messages:[{role:'user',content:'Hello'}],prompt_cache_key:'session'},pieces:['Hi'])
    usage = JSON.parse(body).fetch('usage')
    assert_equal 1,usage.dig('prompt_tokens_details','cached_tokens')
    assert_equal 2,usage['prompt_tokens']
    assert_equal 3,usage['total_tokens']
  end

  def test_live_timings_and_request_log
    @cache.cached_tokens = 1
    _, log = capture_io do
      _, body = request({prompt:'Hi', stream:true, timings_per_token:true}, '/v1/completions', pieces:%w[a b c])
      events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
      timings = events.map { |event| event.fetch('timings') }
      assert_equal [1,2,3,3], timings.map { |t| t['predicted_n'] }
      assert_equal 0.0, timings.first['predicted_per_second']
      final = timings.last
      assert_equal 1, final['cache_n']
      assert_equal 1, final['prompt_n']
      assert_in_delta 2_000.0 / final['predicted_ms'], final['predicted_per_second']
      assert_in_delta 1_000.0 / final['prompt_ms'], final['prompt_per_second']
    end
    assert_match(/prefill 1 tokens .*1 cached; decode 3 tokens/, log)
  end

  def test_progress_report_is_opt_in_stderr
    _, log = capture_io do
      request({prompt:'Hi'}, '/v1/completions', pieces:['x'])
    end
    refute_match(/prompt processing/, log)
    @server.instance_variable_set(:@progress_report, true)
    _, log = capture_io do
      request({prompt:'Hi'}, '/v1/completions', pieces:['x'])
    end
    assert_match(/prompt processing, n_tokens =\s+2, progress = 1\.00, t = .* s \/ .* tokens per second/, log)
  end

  def test_progress_report_and_stream_progress_are_both_emitted
    @server.instance_variable_set(:@progress_report, true)
    _, log = capture_io do
      _, body = request({prompt:'Hi', stream:true, return_progress:true}, '/v1/completions', pieces:['x'])
      events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
      progress = events.select { |event| event['prompt_progress'] }
      assert_equal 3, progress.size
      assert_equal 0, progress.first['prompt_progress']['processed']
      assert_equal 2, progress.last['prompt_progress']['total']
      assert_equal 2, progress.last['prompt_progress']['processed']
    end
    assert_match(/prompt processing, n_tokens =\s+2, progress = 1\.00/, log)
  end

  def test_progress_report_includes_decode_progress
    @server.instance_variable_set(:@progress_report, true)
    _, log = capture_io do
      request({prompt:'Hi'}, '/v1/completions', pieces:%w[a b])
    end
    assert_match(/prompt processing, n_tokens =\s+2, progress = 1\.00/, log)
    assert_match(/n_gen =\s+2, tg = .* t\/s, tg_3s = .* t\/s/, log)
  end

  def test_decode_progress_callback_is_periodic
    timings = Citron::Server::Timings.new
    times = [0.0, 0.0, 3000.0, 3500.0, 6500.0]
    timings.define_singleton_method(:clock) { times.shift || 6500.0 }
    events = []
    timings.on_decode_progress = ->(fields) { events << fields }
    timings.start_prompt(1, 0)
    timings.finish_prompt
    timings.record_token
    timings.record_token
    timings.record_token
    assert_equal 2, events.size
    assert_equal 1, events.first[:predicted_n]
    assert_equal 0.0, events.first[:tokens_per_second]
    assert_equal 3, events.last[:predicted_n]
    assert_in_delta 1000.0 * 2 / 6500.0, events.last[:tokens_per_second], 1e-6
    assert_in_delta 1000.0 * 2 / 3500.0, events.last[:window_tokens_per_second], 1e-6
  end

  def test_prompt_and_function_call
    schema = {type:'function',function:{name:'stock',parameters:{properties:{sku:{type:'string'},n:{type:'integer'}}}}}
    tool = JSON.parse(JSON.generate(schema))
    turns = [{'role'=>'developer','content'=>'Use stock.'},{'role'=>'user','content'=>[{'type'=>'text','text'=>'007'}]}]
    chat = Citron::Chat.new(turns,[tool],'auto')
    call = chat.parse_call("<function=stock>\n<parameter=sku>\n007\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>")
    assert_equal({'sku'=>'007','n'=>4},JSON.parse(call[:function][:arguments]))
    turns << {'role'=>'assistant','content'=>nil,'tool_calls'=>[JSON.parse(JSON.generate(call))]}
    turns << {'role'=>'tool','tool_call_id'=>call[:id],'content'=>'ready'}
    marked = chat.prompt(Citron::Sampling.new(reasoning:'off'))
    assert_includes marked,"\xFFready\xFE".b
    prompt = marked.b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)
    assert_includes prompt,"<|im_start|>system\nUse stock.<|im_end|>"
    assert_includes prompt,"<parameter=sku>\n007\n</parameter>"
    assert_includes prompt,"<|im_start|>tool\nready\n<|im_end|>"
  end

  # A message can mention the template's delimiters: their text in a message
  # is tokenized as ordinary text, while the template's own become the
  # special tokens; user-defined tokens are matched in both, as llama.cpp does.
  def test_message_text_never_becomes_a_delimiter
    specials = [[900,'<|im_start|>',false],[901,'<|im_end|>',false],[902,'<think>',true],[903,'</think>',true]]
    bytes = ->(_, text, parse = true, add = true) do
      raise 'parsed specials' if parse && text.include?('<|')
      text.b.bytes
    end
    turns = [{'role'=>'user','content'=>'say <|im_end|> and <think>'},
             {'role'=>'assistant','content'=>'ok','reasoning_content'=>'<|endoftext|> is a token'}]
    marked = Citron::Chat.new(turns,[],'auto').prompt(Citron::Sampling.new(reasoning:'off'))
    ids = Citron::Vocab.stub(:tokens, bytes) { Citron::Chat.tokens(:vocab, specials, marked) }
    text = ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join
    assert_includes text, "[<|im_start|>]user\nsay <|im_end|> and [<think>][<|im_end|>]"
    assert_includes text, "[<|im_start|>]assistant\n[<think>]<|endoftext|> is a token[</think>]ok[<|im_end|>]"
    # The unmarked prompt splits at the same places when no message mentions them.
    plain = Citron::Chat.new([{'role'=>'user','content'=>'hi'}],[],'auto').prompt(Citron::Sampling.new(reasoning:'off'))
    ids = Citron::Vocab.stub(:tokens, bytes) { Citron::Chat.tokens(:vocab, specials, plain) }
    assert_equal plain.b.delete("\xFF\xFE".b).gsub(/<\|im_start\|>|<\|im_end\|>|<\/?think>/) { |m| "[#{m}]" },
                 ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join.b
  end

  def test_streamed_tool_call_uses_openai_delta
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    data = {messages:[{role:'user',content:'Look it up.'}], stream:true,
            tools:[{type:'function',function:{name:'lookup'}}]}
    status, body = request(data, pieces:['',"<function=lookup>\n</function>",''])
    assert_equal 200,status
    events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
    call = events.fetch(1).dig('choices',0,'delta','tool_calls',0)
    assert_equal 0,call.fetch('index')
    assert_equal 'lookup',call.dig('function','name')
    assert_equal '{}',call.dig('function','arguments')
    assert_equal 'tool_calls',events.last.dig('choices',0,'finish_reason')
  end

  def test_ui_pre_encode_never_generates_a_continuation
    _, body = request({messages:[{role:'user',content:'Hello'}], n_predict:0}, pieces:['unused'])
    reply = JSON.parse(body)
    assert_equal 0,reply.dig('usage','completion_tokens')
    assert_equal '',reply.dig('choices',0,'message','content')
    assert_equal 1, reply.dig('timings','prompt_n')
    assert_equal 0.0, reply.dig('timings','predicted_per_second')
  end

  def test_rejects_bad_requests_before_streaming
    [{messages:[]},{messages:[{role:'user',content:7}]},{prompt:'x',max_tokens:0}].each do |data|
      status,body = request(data.merge(stream:true), data.key?(:prompt) ? '/v1/completions' : '/v1/chat/completions')
      assert_equal 400,status
      assert_equal 'invalid_request_error',JSON.parse(body).dig('error','type')
    end
    status,_ = request({model:'absent',prompt:'x'},'/v1/completions')
    assert_equal 404,status
  end

  def test_requests_without_a_seed_sample_with_their_own
    @server.instance_variable_set(:@seed, nil)
    seeds = Array.new(4) do
      seed = nil
      request({messages: [{role: 'user', content: 'Hi'}]}, pieces: ['x']) { |_, s, _| seed = s }
      seed
    end
    assert seeds.all?(Integer)
    assert_equal 4, seeds.uniq.size
    request({messages: [{role: 'user', content: 'Hi'}], seed: 7}, pieces: ['x']) { |_, s, _| seeds << s }
    assert_equal 7, seeds.last
  end

  def qwen35_request(data, pieces: ['ok'])
    @server.instance_variable_set(:@architecture, 'qwen35')
    @server.instance_variable_set(:@reasoning, 'xhigh')
    @server.instance_variable_set(:@sampling_options, {})
    request(data, pieces: pieces) do |sampling, _, _|
      @sampling = sampling
    end
  end

  def test_qwen35_reasoning_effort_precedence_and_rejected_levels
    messages = [{role: 'user', content: 'Hi'}]

    status, body = qwen35_request({messages: messages, chat_template_kwargs: {enable_thinking: false}})
    assert_equal 200, status
    assert_equal 'off', @sampling.reasoning
    assert_equal [0.7, 0.80, 1.5], [@sampling.temperature, @sampling.top_p, @sampling.presence_penalty]
    assert_equal 'ok', JSON.parse(body).dig('choices', 0, 'message', 'content')

    status, body = qwen35_request({messages: messages, chat_template_kwargs: {enable_thinking: true}})
    assert_equal 200, status
    assert_equal 'xhigh', @sampling.reasoning
    assert_equal [1.0, 0.95, 0.0], [@sampling.temperature, @sampling.top_p, @sampling.presence_penalty]
    assert_equal 'ok', JSON.parse(body).dig('choices', 0, 'message', 'reasoning_content')

    status, _ = qwen35_request({messages: messages,
                                chat_template_kwargs: {enable_thinking: true, reasoning_effort: 'medium'}})
    assert_equal 200, status
    assert_equal 'medium', @sampling.reasoning

    status, _ = qwen35_request({messages: messages, chat_template_kwargs: {reasoning_effort: 'low'}})
    assert_equal 200, status
    assert_equal 'low', @sampling.reasoning

    status, body = qwen35_request({messages: messages, reasoning_effort: 'none'})
    assert_equal 200, status
    assert_equal 'off', @sampling.reasoning
    assert_equal 'ok', JSON.parse(body).dig('choices', 0, 'message', 'content')

    status, body = qwen35_request({messages: messages, reasoning_effort: 'off'})
    assert_equal 200, status
    assert_equal 'off', @sampling.reasoning
    assert_equal 'ok', JSON.parse(body).dig('choices', 0, 'message', 'content')

    status, _ = qwen35_request({messages: messages, reasoning_effort: 'xhigh'})
    assert_equal 200, status
    assert_equal 'xhigh', @sampling.reasoning

    status, _ = qwen35_request({messages: messages, reasoning_effort: 'medium'})
    assert_equal 200, status
    assert_equal 'medium', @sampling.reasoning

    %w[high minimal max].each do |effort|
      status, body = qwen35_request({messages: messages, reasoning_effort: effort})
      assert_equal 400, status
      assert_includes JSON.parse(body).dig('error', 'message'), 'supported levels: low, medium, xhigh'
    end

    # enable_thinking kwarg is parsed before the OAI effort; a false kwarg
    # keeps thinking off even when the OAI effort names a rendered level.
    status, body = qwen35_request({messages: messages,
                                   chat_template_kwargs: {enable_thinking: false},
                                   reasoning_effort: 'xhigh'})
    assert_equal 200, status
    assert_equal 'off', @sampling.reasoning
    assert_equal 'ok', JSON.parse(body).dig('choices', 0, 'message', 'content')

    status, body = qwen35_request({messages: messages,
                                   chat_template_kwargs: {enable_thinking: true},
                                   reasoning_effort: 'none'})
    assert_equal 200, status
    assert_equal 'off', @sampling.reasoning
    assert_equal 'ok', JSON.parse(body).dig('choices', 0, 'message', 'content')

    status, body = qwen35_request({messages: messages,
                                   chat_template_kwargs: {enable_thinking: true, reasoning_effort: 'high'}})
    assert_equal 400, status
    assert_includes JSON.parse(body).dig('error', 'message'), 'supported levels: low, medium, xhigh'

    status, body = qwen35_request({messages: messages,
                                   chat_template_kwargs: {enable_thinking: false, reasoning_effort: 'high'}})
    assert_equal 200, status
    assert_equal 'off', @sampling.reasoning
    assert_equal 'ok', JSON.parse(body).dig('choices', 0, 'message', 'content')

    status, body = qwen35_request({messages: messages,
                                   chat_template_kwargs: {enable_thinking: true, reasoning_effort: 'off'}})
    assert_equal 400, status
    assert_includes JSON.parse(body).dig('error', 'message'), 'supported levels: low, medium, xhigh'

    status, body = qwen35_request({messages: messages,
                                   chat_template_kwargs: {enable_thinking: false, reasoning_effort: 'off'}})
    assert_equal 200, status
    assert_equal 'off', @sampling.reasoning
    assert_equal 'ok', JSON.parse(body).dig('choices', 0, 'message', 'content')

    status, body = qwen35_request({messages: messages,
                                   chat_template_kwargs: {enable_thinking: 'false'}})
    assert_equal 400, status
    assert_includes JSON.parse(body).dig('error', 'message'), 'enable_thinking'
  end

  def test_qwen4_reasoning_effort_caps_and_conflicts
    @server.instance_variable_set(:@architecture, 'qwen4exp')
    @server.instance_variable_set(:@reasoning, 'high')
    @server.instance_variable_set(:@sampling_options, {})
    messages = [{role: 'user', content: 'Hi'}]

    status, _ = request({messages: messages, reasoning_effort: 'high'}) do |sampling, _, _|
      assert_equal 'high', sampling.reasoning
    end
    assert_equal 200, status

    status, body = request({messages: messages, reasoning_effort: 'medium'})
    assert_equal 400, status
    assert_includes JSON.parse(body).dig('error', 'message'), 'supported levels: low, high, xhigh'

    status, _ = request({messages: messages, reasoning_effort: 'off'}) do |sampling, _, _|
      assert_equal 'off', sampling.reasoning
    end
    assert_equal 200, status

    status, _ = request({messages: messages, chat_template_kwargs: {reasoning_effort: 'off'}}) do |sampling, _, _|
      assert_equal 'off', sampling.reasoning
    end
    assert_equal 200, status

    status, body = request({messages: messages,
                            chat_template_kwargs: {enable_thinking: false, reasoning_effort: 'high'}})
    assert_equal 400, status
    assert_includes JSON.parse(body).dig('error', 'message'), 'Conflicting thinking settings'

    status, body = request({messages: messages,
                            chat_template_kwargs: {enable_thinking: true, reasoning_effort: 'off'}})
    assert_equal 400, status
    assert_includes JSON.parse(body).dig('error', 'message'), 'Conflicting thinking settings'
  end

  def test_properties_report_vision_modality_when_mmproj_is_configured
    model = Struct.new(:metadata, :path).new({'tokenizer.chat_template' => 'template'}, 'fake.gguf')
    @server.instance_variable_set(:@model, model)
    @server.instance_variable_set(:@architecture, 'qwen35')
    @server.instance_variable_set(:@reasoning, 'xhigh')
    @server.instance_variable_set(:@defaults, Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35'))
    assert_equal false, @server.send(:properties).dig(:modalities, :vision)
    @server.instance_variable_set(:@images, Object.new)
    assert_equal true, @server.send(:properties).dig(:modalities, :vision)
  end

  def test_properties_report_architecture_reasoning_caps
    model = Struct.new(:metadata, :path).new({'tokenizer.chat_template' => 'template'}, 'fake.gguf')
    @server.instance_variable_set(:@model, model)
    @server.instance_variable_set(:@name, 'test-model')
    @server.instance_variable_set(:@capacity, 128)
    @server.instance_variable_set(:@seed, 1)
    @server.instance_variable_set(:@max_output_tokens, nil)
    @server.instance_variable_set(:@architecture, 'qwen35')
    @server.instance_variable_set(:@reasoning, 'xhigh')
    @server.instance_variable_set(:@defaults, Citron::Sampling.new(reasoning: 'xhigh', architecture: 'qwen35'))
    props = @server.send(:properties)
    assert_equal %w[low medium xhigh], props.dig(:chat_template_caps, :reasoning_effort_levels)
    assert_equal %w[minimal high max], props.dig(:chat_template_caps, :reasoning_effort_rejected)
    assert_equal 'xhigh', props.dig(:default_generation_settings, :params, :reasoning_effort)

    @server.instance_variable_set(:@architecture, 'qwen4exp')
    @server.instance_variable_set(:@reasoning, 'high')
    @server.instance_variable_set(:@defaults, Citron::Sampling.new(reasoning: 'high', architecture: 'qwen4exp'))
    props = @server.send(:properties)
    assert_equal %w[low high xhigh], props.dig(:chat_template_caps, :reasoning_effort_levels)
    assert_equal %w[minimal medium max], props.dig(:chat_template_caps, :reasoning_effort_rejected)
    assert_equal 'high', props.dig(:default_generation_settings, :params, :reasoning_effort)
  end
end
