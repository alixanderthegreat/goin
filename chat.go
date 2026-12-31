package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	endOfText  = "<|endoftext|>"
	imStart    = "<|im_start|>"
	imEnd      = "<|im_end|>"
	seeOpen    = "<|vision_start|>"
	seeClose   = "<|vision_end|>"
	thinkOpen  = "<think>"
	thinkClose = "</think>"
	callOpen   = "<tool_call>"
	callClose  = "</tool_call>"
)

// chat is a conversation as OpenAI's API gives it.
type chat struct {
	Messages []message         `json:"messages"`
	Tools    []json.RawMessage `json:"tools"`
	Thinking *bool             `json:"enable_thinking"`
	Effort   string            `json:"reasoning_effort"`

	eyes     eyes     // nil if there can be no pictures
	spoken   bool     // the reply will be heard
	pictures pictures // what prompt found
}

type message struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"`
	Reasoning  json.RawMessage `json:"reasoning_content"`
	Reasoning2 json.RawMessage `json:"reasoning"` // another name for it
	Calls      []toolCall      `json:"tool_calls"`
	CallID     string          `json:"tool_call_id"`
	Name       string          `json:"name"` // a tool's, in what it answered
}

type toolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"function"`
}

// effort gives the level of reasoning the model is told. Names that only other models have go to the nearest.
func (c *chat) effort() (string, error) {
	level, ok := map[string]string{"": "", "xhigh": "xhigh", "high": "high", "medium": "high", "low": "low", "minimal": "low",
		"off": "off", "none": "off"}[strings.ToLower(c.Effort)]
	if !ok {
		return "", fmt.Errorf("reasoning_effort %q: want xhigh, high, low or off", c.Effort)
	}
	think := c.Thinking == nil || *c.Thinking
	switch {
	case level == "" && think:
		return "high", nil
	case level == "":
		return "off", nil
	case c.Thinking != nil && think == (level == "off"):
		return "", fmt.Errorf("enable_thinking %v and reasoning_effort %q contradict each other", think, c.Effort)
	}
	return level, nil
}

// silent tells whether a request wants no reasoning at all.
func (c *chat) silent() bool {
	return c.Thinking != nil && !*c.Thinking || slices.Contains([]string{"off", "none"}, strings.ToLower(c.Effort))
}

// prompt gives the tokens of a chat up to where the model's reply starts, by the rules of the checkpoint's
// encoding_qwen4.py. system is the length of the part before the first message that isn't the system's.
func (t *tokenizer) prompt(c *chat) (ids []int, system int, err error) {
	effort, err := c.effort()
	if err != nil {
		return nil, 0, err
	}
	if len(c.Messages) == 0 {
		return nil, 0, errors.New("no messages")
	}
	c.pictures = pictures{}
	p := &prompter{t: t, pictures: c.pictures}
	p.markup(imStart + "system\n")
	p.text("Reasoning effort is set to " + effort + ".")
	if len(c.Tools) > 0 {
		if err := p.tools(c.Tools); err != nil {
			return nil, 0, err
		}
	}
	p.markup(imEnd + "\n")
	leading := true
	for i, m := range orderResults(c.Messages) {
		if m.Role == "developer" {
			m.Role = "system"
		}
		if leading = leading && m.Role == "system"; !leading && system == 0 {
			system = len(p.ids)
		}
		if err := p.message(i, &m, c.eyes); err != nil {
			return nil, 0, err
		}
	}
	if leading {
		system = len(p.ids)
	}
	p.markup(imStart + "assistant\n")
	p.markup(thinkOpen)
	if effort == "off" {
		p.markup(thinkClose)
	}
	return p.ids, system, nil
}

// prompter writes a chat as tokens. Every part of a message is tokenized on its own and as text, so what a message
// says can't become a control token.
type prompter struct {
	t        *tokenizer
	ids      []int
	pictures pictures
}

func (p *prompter) markup(s string) { p.ids = p.t.markup(p.ids, s) }
func (p *prompter) text(s string)   { p.ids = p.t.text(p.ids, s) }

func (p *prompter) see(x *picture) {
	p.pictures[x.id] = x
	p.markup(seeOpen)
	for i := range x.rows * x.cols {
		p.ids = append(p.ids, x.id+i)
	}
	p.markup(seeClose)
}

func (p *prompter) say(parts []part) {
	for _, x := range parts {
		switch {
		case x.picture != nil:
			p.see(x.picture)
		case x.video != nil:
			// The checkpoint's processing_qwen4.py leaves marks around it all too. transformers 5.26 and vLLM take them off, and
			// the model tells better without them what happens when.
			for i, pair := range x.video.pairs {
				p.markup(fmt.Sprintf("<%.1f seconds>", x.video.times[i]))
				p.see(pair)
			}
		default:
			p.text(x.text)
		}
	}
}

// tools tells the model what it may call, and how.
func (p *prompter) tools(all []json.RawMessage) error {
	p.markup("\n\n")
	p.markup("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
		"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
	for i, raw := range all {
		v, err := parseValue(raw)
		if err != nil || v.kind != '{' {
			return fmt.Errorf("tool %d isn't a JSON object", i)
		}
		if f, ok := v.fields["function"]; !ok || v.fields["type"].text != "function" {
			if !ok {
				f = v
			}
			v = value{kind: '{', keys: []string{"type", "function"}, fields: map[string]value{"type": {kind: '"', text: "function"}, "function": f}}
		}
		p.text(v.String())
		p.markup("\n")
	}
	p.markup("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
	p.markup(callOpen + "\n")
	p.text("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
	p.markup(callClose)
	return nil
}

// message writes the chat's message i.
func (p *prompter) message(i int, m *message, e eyes) error {
	content, err := parts(m.Content, e)
	if err != nil {
		return fmt.Errorf("message %d: %w", i, err)
	}
	switch m.Role {
	case "system", "user":
		p.markup(imStart + m.Role + "\n")
		p.say(content)
		p.markup(imEnd + "\n")
	case "tool":
		p.markup(imStart + "tool\n")
		p.say(content)
		p.markup("\n" + imEnd + "\n")
	case "assistant":
		return p.reply(i, m, content)
	default:
		return fmt.Errorf("message %d has the role %q", i, m.Role)
	}
	return nil
}

// reply writes an earlier reply of the model's: its reasoning, what it said and its calls.
func (p *prompter) reply(i int, m *message, content []part) error {
	raw := m.Reasoning
	if raw == nil {
		raw = m.Reasoning2
	}
	reasoning, err := reasoningText(raw)
	if err != nil {
		return fmt.Errorf("message %d's reasoning: %w", i, err)
	}
	p.markup(imStart + "assistant\n")
	p.markup(thinkOpen)
	p.text(strings.TrimFunc(reasoning, pySpace))
	p.markup(thinkClose)
	p.say(trimParts(content))
	for _, call := range m.Calls {
		body, err := callText(&call)
		if err != nil {
			return fmt.Errorf("message %d's call of %s: %w", i, call.Function.Name, err)
		}
		p.markup(callOpen + "\n")
		p.text(body)
		p.markup(callClose)
	}
	p.markup(imEnd)
	p.markup("\n")
	return nil
}

// pySpace is what Python's strip takes off.
func pySpace(r rune) bool { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f }

// part is a piece of a message: a text, a picture or a video.
type part struct {
	text    string
	picture *picture
	video   *video
}

func (x part) said() bool { return x.picture == nil && x.video == nil }

// trimParts trims the parts as if they were one text, up to a picture.
func trimParts(all []part) []part {
	all = slices.Clone(all)
	for i := range all {
		if all[i].text = strings.TrimLeftFunc(all[i].text, pySpace); all[i] != (part{}) {
			break
		}
	}
	for i := len(all) - 1; i >= 0; i-- {
		if all[i].text = strings.TrimRightFunc(all[i].text, pySpace); all[i] != (part{}) {
			break
		}
	}
	return all
}

// parts gives what a message says, with the pictures that e makes of it. Without e it can have none.
func parts(raw json.RawMessage, e eyes) (all []part, err error) {
	if raw == nil {
		return nil, nil
	}
	v, err := parseValue(raw)
	if err != nil {
		return nil, err
	}
	switch v.kind {
	case 'n':
		return nil, nil
	case '"':
		return []part{{text: v.text}}, nil
	case '[':
		for _, x := range v.items {
			switch kind := x.fields["type"].text; {
			case x.kind == '"':
				all = append(all, part{text: x.text})
			case kind == "text":
				all = append(all, part{text: x.fields["text"].text})
			case (kind == "image_url" || kind == "video") && e == nil:
				return nil, errors.New("this server takes no pictures")
			case kind == "image_url":
				url := x.fields["image_url"]
				if url.kind == '{' {
					url = url.fields["url"]
				}
				p, err := e.picture(url.text)
				if err != nil {
					return nil, fmt.Errorf("a picture: %w", err)
				}
				all = append(all, part{picture: p})
			case kind == "input_audio":
				l, ok := e.(hearer)
				if !ok {
					return nil, errors.New("this server takes no sound")
				}
				p, err := l.hear(x.fields["input_audio"].fields["data"].text)
				if err != nil {
					return nil, fmt.Errorf("a sound: %w", err)
				}
				all = append(all, part{picture: p})
			case kind == "video":
				v, err := videoPart(x, e)
				if err != nil {
					return nil, fmt.Errorf("a video: %w", err)
				}
				all = append(all, part{video: v})
			default:
				return nil, fmt.Errorf("content of type %q isn't supported", kind)
			}
		}
		return all, nil
	}
	return []part{{text: v.String()}}, nil
}

// videoPart reads {"type": "video", "video": [the frames' URLs], "fps": how many of them there are to a second}.
func videoPart(x value, e eyes) (*video, error) {
	frames, rate := x.fields["video"], float64(usualRate)
	if frames.kind != '[' {
		return nil, errors.New("want its frames, as a list of data: URLs")
	}
	urls := make([]string, len(frames.items))
	for i, f := range frames.items {
		urls[i] = f.text
	}
	if fps, ok := x.fields["fps"]; ok && fps.kind != 'n' {
		var err error
		if rate, err = strconv.ParseFloat(fps.String(), 64); err != nil {
			return nil, errors.New("fps isn't a number")
		}
	}
	return e.video(urls, rate)
}

func reasoningText(raw json.RawMessage) (string, error) {
	if raw == nil {
		return "", nil
	}
	v, err := parseValue(raw)
	if err != nil {
		return "", err
	}
	switch v.kind {
	case 'n':
		return "", nil
	case '"':
		return v.text, nil
	case '[':
		var b strings.Builder
		for _, x := range v.items {
			if kind, ok := x.fields["type"]; x.kind == '{' && (!ok || kind.kind == 'n' || kind.text == "text") {
				x = x.fields["text"]
			}
			if x.kind == '"' {
				b.WriteString(x.text)
			} else if x.kind != 0 {
				x.write(&b)
			}
		}
		return b.String(), nil
	}
	return v.String(), nil
}

// callText writes a call as the model does.
func callText(call *toolCall) (string, error) {
	var b strings.Builder
	b.WriteString("<function=" + call.Function.Name + ">\n")
	all, err := callArguments(call)
	if err != nil {
		return "", err
	}
	for _, x := range all {
		for _, k := range x.keys {
			s := x.fields[k].text
			if x.fields[k].kind != '"' {
				s = x.fields[k].String()
			}
			b.WriteString("<parameter=" + k + ">\n" + s + "\n</parameter>\n")
		}
	}
	b.WriteString("</function>\n")
	return b.String(), nil
}

// callArguments reads a call's arguments: a JSON object, or a list of them, and as OpenAI's API has it, in a string.
func callArguments(call *toolCall) (all []value, err error) {
	args := value{kind: 'n'}
	if raw := call.Function.Arguments; raw != nil {
		if args, err = parseValue(raw); err != nil {
			return nil, err
		}
	}
	if args.kind == '"' {
		s := strings.TrimFunc(args.text, pySpace)
		if args = (value{kind: 'n'}); s != "" {
			if args, err = parseValue([]byte(s)); err != nil {
				return nil, fmt.Errorf("the arguments aren't JSON: %w", err)
			}
			if args.kind == 'n' {
				return nil, errors.New("the arguments aren't an object")
			}
		}
	}
	all = []value{args}
	if args.kind == '[' {
		all = args.items
	} else if args.kind == 'n' {
		all = nil
	}
	for _, x := range all {
		if x.kind != '{' {
			return nil, errors.New("the arguments aren't an object")
		}
	}
	return all, nil
}

// orderResults puts every run of tool results in the order of the calls they answer, if it is known for all.
func orderResults(all []message) []message {
	all = slices.Clone(all)
	var calls []toolCall
	for i := 0; i < len(all); i++ {
		if all[i].Role == "assistant" {
			calls = all[i].Calls
		}
		if all[i].Role != "tool" {
			continue
		}
		from := i
		for i < len(all) && all[i].Role == "tool" {
			i++
		}
		run := all[from:i]
		i--
		at := func(m message) int {
			return slices.IndexFunc(calls, func(c toolCall) bool { return c.ID != "" && c.ID == m.CallID })
		}
		if !slices.ContainsFunc(run, func(m message) bool { return at(m) < 0 }) {
			slices.SortStableFunc(run, func(a, b message) int { return at(a) - at(b) })
		}
	}
	return all
}

// delta is a piece of a reply: some text of one kind, or a whole call.
type delta struct {
	reasoning, content string
	call               *toolCall
}

// format is how a chat model's prompts and replies are written, and how it is meant to be sampled.
type format struct {
	prompt  func(c *chat) (ids []int, system int, err error)
	reader  func(c *chat, callID string) replyReader // for what follows a prompt of c
	sampler sampler
	least   int // tokens that it may think for whoever wants no thinking, if it can't do without
}

// replyReader reads a reply, token by token. A token is reasoning, or the answer's, or, in some formats, about what follows.
type replyReader interface {
	add(id int) delta
	end() delta      // what is left when the reply stops
	ended() bool     // the model ended its turn
	reasoning() bool // the next token is reasoning
	answering() bool // the next token is the answer's
	// must gives the token that has to come next, or -1 if any may. spent is that there may be no more reasoning.
	must(spent bool) int
	// allows tells whether a token can come next where it isn't the answer's. held is that the answer has to follow a grammar.
	allows(id int, spent, held bool) bool
	// only gives all that allows takes, in order, or nil if they may be many.
	only(spent, held bool) []int
}

// qwenFormat is that of the released Qwen4 checkpoints.
func qwenFormat(t *tokenizer) format {
	return format{t.prompt, func(c *chat, callID string) replyReader {
		r := t.newReply(c)
		r.callID = callID
		return r
	}, sampler{temperature: 1, topK: 20, topP: 0.95}, 0}
}

// reply reads the model's tokens. The parts are told apart by control tokens, not by what the text says.
type reply struct {
	t        *tokenizer
	tools    []json.RawMessage
	thinking bool
	calling  bool
	body     strings.Builder // of a call
	held     string          // a character's first bytes
	callID   string          // what its calls' names start with
	calls    int
	done     bool // the model ended its turn
}

// newReply is for what follows a prompt of c.
func (t *tokenizer) newReply(c *chat) *reply {
	effort, _ := c.effort()
	return &reply{t: t, tools: c.Tools, thinking: effort != "off", callID: "call_"}
}

func (r *reply) ended() bool     { return r.done }
func (r *reply) reasoning() bool { return r.thinking }
func (r *reply) answering() bool { return !r.thinking }

func (r *reply) must(spent bool) int {
	if spent && r.thinking {
		return r.t.special[thinkClose]
	}
	return -1
}

func (r *reply) allows(id int, _, held bool) bool { return !held || !r.t.ending(id) }
func (r *reply) only(_, _ bool) []int             { return nil }

// add takes the next token, and gives what it completes, if anything.
func (r *reply) add(id int) (d delta) {
	name, special := r.t.names[id]
	if !special {
		if r.calling {
			r.body.WriteString(r.t.piece(id))
			return d
		}
		var s string
		s, r.held = wholeRunes(r.held + r.t.piece(id))
		return r.say(s)
	}
	switch {
	case name == imEnd || name == endOfText:
		d = r.end()
		r.done = true
	case name == thinkClose && r.thinking:
		d = r.flush()
		r.thinking = false
	case name == callOpen && !r.thinking && !r.calling:
		d = r.flush()
		r.calling = true
		r.body.Reset()
	case name == callClose && r.calling:
		r.calling = false
		if call := parseCall(r.body.String(), r.tools); call != nil {
			call.ID = r.callID + strconv.Itoa(r.calls)
			r.calls++
			return delta{call: call}
		}
		return delta{content: strings.ToValidUTF8(callOpen+r.body.String()+callClose, "\ufffd")} // better seen than lost
	case r.calling:
		r.body.WriteString(name)
	default:
		d = r.say(r.held + name)
		r.held = ""
	}
	return d
}

// wholeRunes cuts off the first bytes of a character that s ends in.
func wholeRunes(s string) (whole, held string) {
	for i := 1; i <= min(utf8.UTFMax-1, len(s)); i++ {
		if utf8.RuneStart(s[len(s)-i]) {
			if !utf8.FullRuneInString(s[len(s)-i:]) {
				return s[:len(s)-i], s[len(s)-i:]
			}
			break
		}
	}
	return s, ""
}

// end gives what is left when the reply stops, whether the model ended it or not.
func (r *reply) end() delta {
	if r.calling {
		r.calling = false
		return delta{content: strings.ToValidUTF8(callOpen+r.body.String(), "\ufffd")}
	}
	return r.flush()
}

func (r *reply) flush() delta {
	s := r.held
	r.held = ""
	return r.say(s)
}

func (r *reply) say(s string) delta {
	s = strings.ToValidUTF8(s, "\ufffd")
	if r.thinking {
		return delta{reasoning: s}
	}
	return delta{content: s}
}

var (
	callPattern  = regexp.MustCompile(`(?s)^\s*<function=(.*?)>\r?\n(.*)</function>\s*$`)
	paramPattern = regexp.MustCompile(`(?s)(?:^|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>`)
)

// parseCall reads what is between a call's control tokens, or gives nil if it isn't a call.
func parseCall(body string, tools []json.RawMessage) *toolCall {
	m := callPattern.FindStringSubmatch(strings.ToValidUTF8(body, "\ufffd"))
	if m == nil || strings.TrimSpace(m[1]) == "" {
		return nil
	}
	var names, texts []string
	for _, p := range paramPattern.FindAllStringSubmatch(m[2], -1) {
		names, texts = append(names, p[1]), append(texts, p[2])
	}
	return newCall(m[1], names, texts, tools)
}

// newCall makes a call of a function with parameters as the model wrote them, read as the tools' schemas have them.
func newCall(function string, names, texts []string, tools []json.RawMessage) *toolCall {
	call := &toolCall{Type: "function"}
	call.Function.Name = strings.TrimSpace(function)
	var schemas value
	for _, raw := range tools {
		tool, _ := parseValue(raw)
		all, prefix := []value{tool}, ""
		if tool.fields["type"].text == "namespace" {
			all, prefix = tool.fields["tools"].items, tool.fields["name"].text+"."
		}
		for _, x := range all {
			if f := x.function(); prefix+f.fields["name"].text == call.Function.Name {
				schemas = f.fields["parameters"].fields["properties"]
			}
		}
	}
	args := value{kind: '{', fields: map[string]value{}}
	for i, name := range names {
		if _, ok := args.fields[name]; !ok {
			args.keys = append(args.keys, name)
		}
		args.fields[name] = argument(texts[i], schemaType(schemas.fields[name]))
	}
	text, _ := json.Marshal(args.String()) // a string, as OpenAI's API has it
	call.Function.Arguments = text
	return call
}

// argument reads a parameter as its schema has it. What doesn't fit stays a string.
func argument(s, kind string) value {
	raw := value{kind: '"', text: s}
	if kind == "string" {
		return raw
	}
	v, err := parseValue([]byte(s))
	if err != nil {
		return raw
	}
	fits := true
	switch kind {
	case "integer":
		if v.kind == '0' && strings.ContainsAny(v.text, ".eE") {
			whole, isWhole := strings.CutSuffix(pyNumber(v.text), ".0")
			v.text, fits = whole, isWhole
		}
		fits = fits && v.kind == '0'
	case "number":
		fits = v.kind == '0'
	case "boolean":
		fits = v.kind == 't' || v.kind == 'f'
	case "object":
		fits = v.kind == '{'
	case "array":
		fits = v.kind == '['
	case "null":
		fits = v.kind == 'n'
	}
	if !fits {
		return raw
	}
	return v
}

// schemaType gives the type a JSON schema asks for, or "" when that isn't plain.
func schemaType(v value) string {
	kinds := v.fields["type"]
	if kinds.kind == '"' {
		return strings.ToLower(kinds.text)
	}
	if kinds.kind == '[' {
		for _, x := range kinds.items {
			if x.text != "null" {
				return strings.ToLower(x.text)
			}
		}
		return "null"
	}
	for _, union := range []string{"anyOf", "oneOf"} {
		for _, x := range v.fields[union].items {
			if kind := schemaType(x); kind != "" && kind != "null" {
				return kind
			}
		}
	}
	if _, ok := v.fields["properties"]; ok {
		return "object"
	}
	if _, ok := v.fields["items"]; ok {
		return "array"
	}
	if all := v.fields["enum"].items; len(all) > 0 && !slices.ContainsFunc(all, func(x value) bool { return x.kind != '"' }) {
		return "string"
	}
	return ""
}
