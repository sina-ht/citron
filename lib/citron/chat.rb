require 'base64'
require 'json'
require 'securerandom'
require_relative 'sampling'

module Citron
  # Text turns, images and function calls in the GGUF chat template.
  class Chat
    IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'
    VIDEO = '<|vision_start|><|video_pad|><|vision_end|>'
    TOOL_INSTRUCTIONS = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>".freeze

    # Message text is marked in the rendered prompt with bytes that valid UTF-8
    # never contains, so that the tokens of its text are never read as the
    # template's delimiters (see Chat.tokens).
    OPEN = "\xFF".b.freeze
    CLOSE = "\xFE".b.freeze
    attr_reader :tools

    # The bytes of each image in the last prompt, in order of appearance.
    attr_reader :images

    def initialize(messages, tools, choice, architecture: nil, template_kwargs: {})
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise ArgumentError, 'tool_choice must be auto or none' unless %w[auto none].include?(choice)
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      @messages = messages
      @tools = choice == 'none' ? [] : tools
      @architecture = architecture || 'qwen4exp'
      @template_kwargs = template_kwargs || {}
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && identifier?(f['name'])
        params = f.fetch('parameters', {})
        raise ArgumentError, 'expected function parameters schema' unless params.is_a?(Hash) && params.fetch('properties',{}).is_a?(Hash)
        [f['name'],params.fetch('properties',{})]
      end
    end

    def prompt(sampling)
      @images = []
      return qwen35_prompt(sampling) if @architecture == 'qwen35'
      qwen4_prompt(sampling)
    end

    # The tokens of a prompt rendered by #prompt. As llama.cpp does, the text of
    # special tokens (SPECIALS, from Vocab.specials) is matched first, longest
    # first, and the text between them is tokenized as ordinary text. Within
    # message text only user-defined tokens are matched, as llama.cpp does when
    # not parsing special tokens, so that a message can mention <|im_end|>
    # without ending itself. Without such mentions, the tokens are those of the
    # unmarked prompt tokenized whole.
    def self.tokens(vocab, specials, marked)
      text = +''.b
      spans = []
      position = 0
      while (open = marked.index(OPEN, position))
        close = marked.index(CLOSE, open + 1) or raise ArgumentError, 'unterminated message text'
        text << marked.byteslice(position, open - position)
        spans << [text.bytesize, text.bytesize + close - open - 1]
        text << marked.byteslice(open + 1, close - open - 1)
        position = close + 1
      end
      text << marked.byteslice(position, marked.bytesize - position)
      inside = ->(from, to) do
        i = spans.bsearch_index { |_, finish| finish > from }
        i && spans[i][0] < to
      end
      pieces = [[0, text.bytesize]]
      specials.each do |id, special, user_defined|
        needle = special.b
        next if needle.empty? || !text.include?(needle)
        pieces = pieces.flat_map do |piece|
          next [piece] if piece.is_a?(Integer)
          from, to = piece
          out = []
          search = from
          while (match = text.index(needle, search)) && match + needle.bytesize <= to
            unless user_defined || !inside.(match, match + needle.bytesize)
              search = match + 1
              next
            end
            out << [from, match] if match > from
            out << id
            from = search = match + needle.bytesize
          end
          out << [from, to] if to > from
          out
        end
      end
      ids = Vocab.tokens(vocab, 'a', true, true)
      bare = Vocab.tokens(vocab, 'a', false, false)
      cut = ids.each_cons(bare.size).find_index(bare) || 0
      head, tail = ids.first(cut), ids.drop(cut + bare.size)
      head + pieces.flat_map do |piece|
        next [piece] if piece.is_a?(Integer)
        Vocab.tokens(vocab, text.byteslice(piece[0], piece[1] - piece[0]).force_encoding(Encoding::UTF_8), false, false)
      end + tail
    end

    def parse_call(text)
      match = /\A\s*<function=([^>\n]+)>\s*(.*?)\s*<\/function>\s*\z/m.match(text)
      return unless match && (properties = @schemas[match[1]])
      args = {}
      rest = match[2]
      until rest.empty?
        param = /\A<parameter=([^>\n]+)>\n?(.*?)\n?<\/parameter>\s*/m.match(rest)
        return unless param
        key, val = param.captures
        schema = properties[key]
        if schema.is_a?(Hash) && schema['type'] && schema['type'] != 'string'
          begin
            val = JSON.parse(val)
          rescue JSON::ParserError
            # Some schemas allow either strings or other JSON values.
          end
        end
        args[key] = val
        rest = param.post_match
      end
      {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: match[1], arguments: JSON.generate(args)}}
    end

    private

    def identifier?(s) = s.is_a?(String) && !s.empty? && !s.match?(/[<>\r\n]/)

    def checked(text)
      raise ArgumentError, 'expected text message content' unless text.is_a?(String)
      text
    end

    # Text from a message, marked for Chat.tokens.
    def plain(text)
      text = checked(text).dup.force_encoding(Encoding::UTF_8)
      text = text.scrub unless text.valid_encoding?
      text.empty? ? text.b : OPEN + text.b + CLOSE
    end

    # Images arrive inline as data URLs: the server fetches nothing.
    def image_bytes(image)
      url = image.is_a?(Hash) ? image['url'] : image
      match = %r{\Adata:image/[\w.+-]+;base64,(.*)\z}m.match(url.to_s)
      raise ArgumentError, 'expected an image as a base64 data URL' unless match
      Base64.decode64(match[1])
    end

    def render_call(call)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{plain(f['name'])}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{plain(key)}>\n#{plain(checked(value.is_a?(String) ? value : JSON.generate(value)))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end

    def qwen4_prompt(sampling)
      header = "<|im_start|>system\nReasoning effort is set to #{Sampling::DEFAULT_EFFORT}."
      unless @tools.empty?
        header << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        header << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        @tools.each { |tool| header << "#{plain(JSON.generate(tool))}\n" }
        header << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        header << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
      end
      turns = @messages.map do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        content = msg['content']
        if content.is_a?(Array)
          content = content.map do |part|
            raise ArgumentError, 'expected a text or image content part' unless part.is_a?(Hash) && %w[text image_url].include?(part['type'])
            next plain(part['text']) if part['type'] == 'text'
            @images << image_bytes(part['image_url'])
            IMAGE
          end.join
        end
        content = '' if content.nil? && role == 'assistant' && msg['tool_calls'].is_a?(Array)
        unless msg['content'].is_a?(Array)
          checked(content)
          content = plain(role == 'assistant' ? content.strip : content)
        end
        if role == 'assistant'
          content = "<think>#{plain(checked(msg.fetch('reasoning_content','')).strip)}</think>#{content}"
          calls = msg.fetch('tool_calls', [])
          raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each { |call| content << render_call(call) }
        elsif role == 'tool'
          content += "\n"
        end
        "<|im_start|>#{role}\n#{content}<|im_end|>\n"
      end
      sampling.format_prompt(header + "<|im_end|>\n" + turns.join)
    end

    def qwen35_prompt(sampling)
      @messages.each do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
      end
      roles = @messages.map { |msg| msg['role'] == 'developer' ? 'system' : msg['role'] }
      if roles.include?('system') && roles.first != 'system'
        raise ArgumentError, 'System message must be at the beginning.'
      end
      last_query_index = @messages.size - 1
      multi_step = true
      @messages.reverse_each.with_index do |msg, rev|
        index = @messages.size - 1 - rev
        if multi_step && roles[index] == 'user'
          content = content_text(msg['content'])
          unless content.start_with?('<tool_response>') && content.end_with?('</tool_response>')
            multi_step = false
            last_query_index = index
          end
        end
      end
      raise ArgumentError, 'No user query found in messages.' if multi_step

      if @template_kwargs.key?('enable_thinking') && !([true,false].include?(@template_kwargs['enable_thinking']))
        raise ArgumentError, 'invalid type for "enable_thinking" (expected boolean)'
      end
      enable_thinking = if @template_kwargs.key?('enable_thinking')
        @template_kwargs['enable_thinking'] == true
      elsif sampling.reasoning.nil?
        true
      else
        sampling.reasoning != 'off'
      end
      effort = if @template_kwargs.key?('reasoning_effort')
        @template_kwargs['reasoning_effort']
      elsif @template_kwargs['enable_thinking'] == true
        Sampling.default_effort('qwen35')
      elsif sampling.reasoning && sampling.reasoning != 'off'
        sampling.reasoning
      else
        Sampling.default_effort('qwen35')
      end
      instructions = ''
      if enable_thinking
        raise ArgumentError, 'unknown reasoning effort' unless Sampling::QWEN35_EFFORTS.include?(effort)
        instructions = Sampling.qwen35_instructions(effort)
      end

      system_msg = roles.first == 'system' ? @messages.first : nil
      header = +''
      if !@tools.empty?
        header << "<|im_start|>system\n"
        header << instructions + "\n\n" unless instructions.empty?
        header << "# Tools\n\nYou have access to the following functions:\n\n<tools>"
        @tools.each { |tool| header << "\n" << plain(JSON.generate(tool)) }
        header << "\n</tools>" << TOOL_INSTRUCTIONS
        if system_msg
          content = trim_rendered(render_content(system_msg['content'], false, system: true))
          header << "\n\n" << content unless content.empty?
        end
        header << "<|im_end|>\n"
      elsif system_msg
        content = trim_rendered(render_content(system_msg['content'], false, system: true))
        if !content.empty?
          header << "<|im_start|>system\n"
          header << instructions + "\n\n" unless instructions.empty?
          header << content << "<|im_end|>\n"
        elsif !instructions.empty?
          header << "<|im_start|>system\n" << instructions << "<|im_end|>\n"
        end
      elsif !instructions.empty?
        header << "<|im_start|>system\n" << instructions << "<|im_end|>\n"
      end

      @image_count = 0
      @video_count = 0
      preserve_thinking = !@template_kwargs.key?('preserve_thinking') || @template_kwargs['preserve_thinking'] == true
      body = +''
      @messages.each_with_index do |msg, index|
        role = roles[index]
        if role == 'system'
          raise ArgumentError, 'System message must be at the beginning.' unless index.zero?
          next
        elsif role == 'user'
          content = trim_rendered(render_content(msg['content'], true))
          body << "<|im_start|>user\n" << content << "<|im_end|>\n"
        elsif role == 'assistant'
          content = trim_rendered(render_content(msg['content'], true))
          reasoning = msg['reasoning_content'].is_a?(String) ? plain(msg['reasoning_content'].strip) : ''
          body << "<|im_start|>assistant\n"
          if preserve_thinking || index > last_query_index
            body << "<think>\n" << reasoning << "\n</think>\n\n"
          end
          body << content
          calls = msg['tool_calls']
          raise ArgumentError, 'tool_calls must be an array' unless calls.nil? || calls.is_a?(Array)
          calls&.each_with_index do |call, call_index|
            if call_index.zero?
              body << "\n\n" unless visible_content(content).empty?
            else
              body << "\n"
            end
            body << render_qwen35_call(call)
          end
          body << "<|im_end|>\n"
        elsif role == 'tool'
          content = trim_rendered(render_content(msg['content'], true))
          body << "<|im_start|>user" if index.positive? && roles[index-1] != 'tool'
          body << "\n<tool_response>\n" << content << "\n</tool_response>"
          if index < @messages.size - 1 && roles[index+1] != 'tool'
            body << "<|im_end|>\n"
          elsif index == @messages.size - 1
            body << "<|im_end|>\n"
          end
        else
          raise ArgumentError, 'Unexpected message role.'
        end
      end
      generation = "<|im_start|>assistant\n" + (enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n")
      header + body + generation
    end

    def render_qwen35_call(call)
      raise ArgumentError, 'invalid assistant tool call' unless call.is_a?(Hash)
      f = call['function'].is_a?(Hash) ? call['function'] : call
      raise ArgumentError, 'invalid assistant tool call' unless identifier?(f['name'])
      args = f['arguments']
      args = {} if args.nil? || args == ''
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{plain(f['name'])}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{plain(key)}>\n#{plain(checked(value.is_a?(String) ? value : JSON.generate(value)))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end

    def render_content(content, do_vision_count, system: false)
      return plain(content) if content.is_a?(String)
      return '' if content.nil?
      raise ArgumentError, 'Unexpected content type.' unless content.is_a?(Array)
      out = +''.b
      content.each do |part|
        raise ArgumentError, 'expected a text or image content part' unless part.is_a?(Hash)
        if part['type'] == 'image_url' || part['type'] == 'image' || part.key?('image_url') || part.key?('image')
          raise ArgumentError, 'System message cannot contain images.' if system
          if do_vision_count
            @image_count += 1
            out << "Picture #{@image_count}: " if @template_kwargs['add_vision_id'] == true
          end
          @images << image_bytes(part['image_url'] || part['image'])
          out << IMAGE
        elsif part['type'] == 'video' || part.key?('video')
          raise ArgumentError, 'video content is unsupported'
        elsif part['type'] == 'text' || part.key?('text')
          out << plain(checked(part['text']))
        else
          raise ArgumentError, 'Unexpected item type in content.'
        end
      end
      out
    end

    def content_text(content)
      return content.strip if content.is_a?(String)
      return '' if content.nil?
      raise ArgumentError, 'Unexpected content type.' unless content.is_a?(Array)
      out = +''
      content.each do |part|
        raise ArgumentError, 'expected a text or image content part' unless part.is_a?(Hash)
        if part['type'] == 'image_url' || part['type'] == 'image' || part.key?('image_url') || part.key?('image')
          out << IMAGE
        elsif part['type'] == 'video' || part.key?('video')
          out << VIDEO
        elsif part['type'] == 'text' || part.key?('text')
          out << checked(part['text'])
        else
          raise ArgumentError, 'Unexpected item type in content.'
        end
      end
      out.strip
    end

    def trim_rendered(s)
      s = s.b
      if s.start_with?(OPEN)
        i = 1
        i += 1 while i < s.bytesize && whitespace?(s.getbyte(i))
        s = OPEN + s.byteslice(i, s.bytesize-i) if i > 1
      elsif !s.empty? && whitespace?(s.getbyte(0))
        i = 0
        i += 1 while i < s.bytesize && whitespace?(s.getbyte(i))
        s = s.byteslice(i, s.bytesize-i)
      end
      if s.end_with?(CLOSE)
        j = s.bytesize - 1
        j -= 1 while j > 0 && whitespace?(s.getbyte(j-1))
        s = s.byteslice(0,j) + CLOSE if j < s.bytesize-1
      elsif !s.empty? && whitespace?(s.getbyte(s.bytesize-1))
        j = s.bytesize
        j -= 1 while j > 0 && whitespace?(s.getbyte(j-1))
        s = s.byteslice(0,j)
      end
      s
    end

    def whitespace?(byte)
      byte == 32 || (byte >= 9 && byte <= 13)
    end

    def visible_content(content)
      content.b.delete("\xFF\xFE".b).strip
    end
  end
end
