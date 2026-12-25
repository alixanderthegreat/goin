package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// The control tokens of Muse Glimmer. A reply is a row of messages, each to someone: to=self is reasoning, to=commentary and
// to=user are said aloud, and anything else is the name of a tool.
const (
	museBegin   = "<|begin_of_text|>"
	museEnd     = "<|end_of_text|>"
	museStart   = "<|start|>"
	museMessage = "<|message|>"
	museMore    = "<|eom|>" // ends a message when the same speaker goes on
	museTurn    = "<|eot|>" // and when not

	museImage      = "<|image_start|>"
	museImageEnd   = "<|image_end|>"
	museVideo      = "<|vid_start|>"
	museVideoFrame = "<|vid_frame_separator|>"
	museVideoEnd   = "<|vid_end|>"
)

func loadMuseTokenizer(dir string) (*tokenizer, error) {
	path := filepath.Join(dir, "tokenizer.json")
	t, err := loadByteTokenizer(path, nextMuse)
	if err != nil {
		return nil, err
	}
	if err := t.controls(path, museBegin, museEnd, museStart, museMessage, museMore, museTurn); err != nil {
		return nil, err
	}
	t.ends = []int{t.special[museEnd], t.special[museTurn]}
	return t, nil
}

var (
	bigs   = []*unicode.RangeTable{unicode.Lu, unicode.Lt, unicode.Lm, unicode.Lo, unicode.M}
	smalls = []*unicode.RangeTable{unicode.Ll, unicode.Lm, unicode.Lo, unicode.M}
)

// nextMuse gives the length of the first piece of s, by the pattern in Muse Glimmer's tokenizer.json. The first alternative that
// matches wins, each letting go of what it took if that helps:
//
//	[^\r\n\p{L}\p{N}]?[BIG]*[SMALL]+(?i:'s|'t|'re|'ve|'m|'ll|'d)? | [^\r\n\p{L}\p{N}]?[BIG]+[SMALL]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//	| \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// where BIG is \p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}, SMALL is \p{Ll}\p{Lm}\p{Lo}\p{M}, and the fourth starts with an optional space.
func nextMuse(s string) int {
	while := func(from int, f func(rune) bool) int {
		for from < len(s) {
			r, n := utf8.DecodeRuneInString(s[from:])
			if !f(r) {
				break
			}
			from += n
		}
		return from
	}
	big := func(r rune) bool { return unicode.IsOneOf(bigs, r) }
	small := func(r rune) bool { return unicode.IsOneOf(smalls, r) }
	mixed := func(from int) int { // [BIG]*[SMALL]+, or 0
		top := while(from, big)
		if end := while(top, small); end > top {
			return end
		}
		for top > from {
			r, n := utf8.DecodeLastRuneInString(s[from:top])
			if small(r) {
				return top
			}
			top -= n
		}
		return 0
	}
	capitals := func(from int) int { // [BIG]+[SMALL]*, or 0
		if top := while(from, big); top > from {
			return while(top, small)
		}
		return 0
	}
	first, size := utf8.DecodeRuneInString(s)
	starts := []int{0}
	if first != '\r' && first != '\n' && !unicode.IsLetter(first) && !unicode.IsNumber(first) {
		starts = []int{size, 0}
	}
	for _, word := range []func(int) int{mixed, capitals} {
		for _, from := range starts {
			if end := word(from); end > 0 {
				return end + shortened(s[end:])
			}
		}
	}
	if unicode.IsNumber(first) {
		end := size
		for range 2 {
			if r, n := utf8.DecodeRuneInString(s[end:]); n > 0 && unicode.IsNumber(r) {
				end += n
			}
		}
		return end
	}
	from := 0
	if first == ' ' {
		from = 1
	}
	mark := func(r rune) bool { return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) }
	if end := while(from, mark); end > from {
		return while(end, func(r rune) bool { return r == '\r' || r == '\n' || r == '/' })
	}
	return spaces(s)
}

// museDate is how a prompt writes the day.
const museDate = "2006-01-02"

// strength gives how hard the model is told to think. It can't be told not to, so off is the least.
func (c *chat) strength() (int, error) {
	n, ok := map[string]int{"": 512, "xhigh": 512, "high": 256, "medium": 32, "low": 8, "minimal": 8, "off": 8, "none": 8}[strings.ToLower(c.Effort)]
	if !ok {
		return 0, fmt.Errorf("reasoning_effort %q: want xhigh, high, medium, low or off", c.Effort)
	}
	if c.Thinking != nil && !*c.Thinking {
		if c.Effort != "" && n > 8 {
			return 0, fmt.Errorf("enable_thinking false and reasoning_effort %q contradict each other", c.Effort)
		}
		n = 8
	}
	return n, nil
}

// musePrompter writes a chat as tokens. What stands between two control tokens is tokenized as one text, so nothing in it can
// become a control token.
type musePrompter struct {
	t        *tokenizer
	ids      []int
	text     strings.Builder
	eyes     eyes
	pictures pictures
}

func (p *musePrompter) say(parts ...string) {
	for _, s := range parts {
		p.text.WriteString(s)
	}
}

func (p *musePrompter) control(name string) {
	p.ids = append(p.t.text(p.ids, p.text.String()), p.t.special[name])
	p.text.Reset()
}

// put writes what a message says, and the marks that the reference's processing_muse_glimmer.py leaves around its pictures.
func (p *musePrompter) put(content []part) {
	see := func(x *picture) {
		p.pictures[x.id] = x
		for i := range x.rows * x.cols {
			p.ids = append(p.ids, x.id+i)
		}
	}
	for _, x := range content {
		switch {
		case x.picture != nil:
			p.control(museImage)
			see(x.picture)
			p.control(museImageEnd)
		case x.video != nil:
			p.control(museVideo)
			for i, pair := range x.video.pairs {
				if i > 0 {
					p.control(museVideoFrame)
				}
				p.ids = p.t.text(p.ids, fmt.Sprintf("Time: %.1fs", x.video.times[i]))
				see(pair)
			}
			p.control(museVideoEnd)
		default:
			p.say(museEsc(x.text))
		}
	}
}

// begin starts a message, whose head says who speaks and to whom.
func (p *musePrompter) begin(head string) {
	p.control(museStart)
	p.say(head)
	p.control(museMessage)
}

// museEsc writes a text as the template does, which breaks up what looks like a control token.
var museEsc = strings.NewReplacer("<|", "< |", "<image>", "< image>", "<video>", "< video>").Replace

func museHead(s string) string { return strings.NewReplacer("\r", " ", "\n", " ").Replace(museEsc(s)) }

func museAttr(s string) string {
	return strings.NewReplacer("&", "&amp;", `"`, "&quot;", "'", "&#39;", "<", "&lt;", ">", "&gt;").Replace(museHead(s))
}

// musePrompt gives the tokens of a chat up to where the model's reply starts, by the rules of the checkpoint's
// chat_template.jinja. system is the length of the part before the first message that isn't the system's.
func (t *tokenizer) musePrompt(c *chat, date string) (ids []int, system int, err error) {
	strength, err := c.strength()
	if err != nil {
		return nil, 0, err
	}
	if len(c.Messages) == 0 {
		return nil, 0, errors.New("no messages")
	}
	c.pictures = pictures{}
	p := &musePrompter{t: t, eyes: c.eyes, pictures: c.pictures}
	rest, told := c.Messages, ""
	if bySystem(&rest[0]) {
		content, err := parts(rest[0].Content, c.eyes)
		if err != nil {
			return nil, 0, fmt.Errorf("message 0: %w", err)
		}
		for _, x := range content {
			if x.picture != nil || x.video != nil {
				return nil, 0, errors.New("message 0: the system's instructions can't have pictures")
			}
			told += museEsc(x.text)
		}
		told = strings.NewReplacer("Reasoning effort", "Reasoning strength", "Reasoning Effort", "Reasoning Strength",
			"reasoning effort", "reasoning strength", "REASONING EFFORT", "REASONING STRENGTH").Replace(told)
		rest = rest[1:]
	}
	tools, recipients, err := museTools(c.Tools)
	if err != nil {
		return nil, 0, err
	}
	all := []string{"You are an open source large language model trained by Meta Superintelligence Labs",
		"Knowledge cutoff: 2026-02-28.", "Current date: " + date + "."}
	if told != "" {
		all = append(all, told)
	}
	if tools != "" {
		all = append(all, tools)
	}
	if !strings.Contains(strings.ToLower(told), "reasoning strength:") {
		all = append(all, "Reasoning strength: "+strconv.Itoa(strength)+".")
	}
	p.control(museBegin)
	p.begin("system")
	p.say(strings.Join(append(all, recipients), "\n\n"))
	p.control(museTurn)
	leading := true
	for i := range rest {
		if leading = leading && bySystem(&rest[i]); !leading && system == 0 {
			system = len(p.ids)
		}
		more := i+1 < len(rest) && rest[i+1].Role == rest[i].Role
		if err := p.message(&rest[i], c.Messages, more); err != nil {
			return nil, 0, fmt.Errorf("message %d: %w", len(c.Messages)-len(rest)+i, err)
		}
	}
	if leading {
		system = len(p.ids)
	}
	p.control(museStart)
	p.say("assistant")
	return p.t.text(p.ids, p.text.String()), system, nil
}

func bySystem(m *message) bool { return m.Role == "system" || m.Role == "developer" }

// message writes one message. more tells whether the next is by the same speaker.
func (p *musePrompter) message(m *message, all []message, more bool) error {
	content, err := parts(m.Content, p.eyes)
	if err != nil {
		return err
	}
	switch m.Role {
	case "system", "developer", "user":
		p.begin(m.Role)
		p.put(content)
		p.control(museTurn)
	case "tool":
		name := m.Name
		if name == "" {
			name = m.CallID
			for _, x := range all {
				for _, call := range x.Calls {
					if m.CallID != "" && call.ID == m.CallID {
						name = call.Function.Name
					}
				}
			}
		}
		if name == "" {
			return errors.New("a tool's message has neither a name nor a tool_call_id")
		}
		p.begin("tool " + museHead(name))
		p.say(`<tool_output name="`, museAttr(name), "\">\n")
		p.put(content)
		p.say("\n</tool_output>")
		p.control(museTurn)
	case "assistant":
		return p.reply(m, content, more)
	default:
		return fmt.Errorf("the role is %q", m.Role)
	}
	return nil
}

// reply writes an earlier reply of the model's: its reasoning, what it said and its calls.
func (p *musePrompter) reply(m *message, content []part, more bool) error {
	silent := !slices.ContainsFunc(content, func(x part) bool { return x != part{} })
	reasoning, err := reasoningText(m.Reasoning)
	if err == nil && reasoning == "" {
		reasoning, err = reasoningText(m.Reasoning2)
	}
	if err != nil {
		return fmt.Errorf("the reasoning: %w", err)
	}
	if reasoning != "" {
		p.begin("assistant to=self")
		p.say(museEsc(reasoning))
		p.control(museMore)
	}
	if len(m.Calls) == 0 {
		if !silent || reasoning == "" {
			p.begin("assistant to=user")
			p.put(content)
			p.control(museTurn)
		}
		return nil
	}
	if !silent {
		p.begin("assistant to=commentary")
		p.put(content)
		p.control(museMore)
	}
	for i := range m.Calls {
		name := m.Calls[i].Function.Name
		args, err := callArguments(&m.Calls[i])
		if err != nil {
			return fmt.Errorf("the call of %s: %w", name, err)
		}
		p.begin("assistant to=" + museHead(name))
		p.say("<atem:function_calls>\n<atem:invoke name=\"", museAttr(name), "\">\n")
		for _, x := range args {
			for _, k := range x.keys {
				s := x.fields[k].text
				if x.fields[k].kind != '"' {
					s = x.fields[k].String()
				}
				p.say(`<atem:parameter name="`, museAttr(k), `">`, museEsc(s), "</atem:parameter>\n")
			}
		}
		p.say("</atem:invoke>\n</atem:function_calls>")
		if i+1 < len(m.Calls) || more {
			p.control(museMore)
		} else {
			p.control(museTurn)
		}
	}
	return nil
}

const (
	museToolsHead = `In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata`
	museToolsTail = `

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as ` + "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`" + `)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.`
	museRecipients = `Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
`
	museRecipientTool = `- "tool" or "[tool name]": the name of the tool to call.
`
	museRecipientUser = `- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: `
)

// truthy is what Python takes for true. Nothing at all isn't.
func (v value) truthy() bool {
	switch v.kind {
	case 't':
		return true
	case '"':
		return v.text != ""
	case '0':
		x, _ := strconv.ParseFloat(v.text, 64)
		return x != 0
	case '{':
		return len(v.keys) > 0
	case '[':
		return len(v.items) > 0
	}
	return false
}

func museQuote(s string) string { return museEsc(value{kind: '"', text: s}.String()) }

// function gives what a tool says of its function, which may be in a field of its own.
func (v value) function() value {
	if f, ok := v.fields["function"]; ok {
		return f
	}
	return v
}

// museTools tells the model what it may call, and lists whom it may write to.
func museTools(all []json.RawMessage) (tools, recipients string, err error) {
	var about, functions strings.Builder
	var names []string
	write := func(name string, f value, deferred bool) {
		description := ""
		if d := f.fields["description"]; d.truthy() {
			if description = d.text; d.kind != '"' {
				description = d.String()
			}
		}
		functions.WriteString("\n{\"name\": " + museQuote(name) + `, "description": `)
		if deferred {
			functions.WriteString(museQuote(description+" [deferred: use tool_search to load full schema]") + `, "defer_loading": true}`)
			return
		}
		parameters := `{"type": "object", "properties": {}, "additionalProperties": false}`
		if p := f.fields["parameters"]; p.truthy() {
			parameters = p.String()
			if _, ok := p.fields["additionalProperties"]; p.kind == '{' && !ok {
				parameters = parameters[:len(parameters)-1] + `, "additionalProperties": false}`
			}
		}
		functions.WriteString(museQuote(description) + `, "parameters": ` + museEsc(parameters) + "}")
	}
	loose := false
	for i, raw := range all {
		v, err := parseValue(raw)
		if err != nil || v.kind != '{' {
			return "", "", fmt.Errorf("tool %d isn't a JSON object", i)
		}
		named := v
		if v.fields["type"].text != "namespace" {
			named = v.function()
		}
		name := named.fields["name"].text
		if name == "" {
			return "", "", fmt.Errorf("tool %d has no name", i)
		}
		if v.fields["type"].text != "namespace" {
			if !loose {
				about.WriteString("\n{\"name\": \"\", \"description\": \"\"}")
				names = append(names, "[func_name] (e.g., "+name+")")
			}
			loose = true
			write(name, named, named.fields["defer_loading"].truthy())
			continue
		}
		// A deferred namespace names its functions only if some of them say that they are not deferred, and then those.
		names = append(names, name+".*")
		deferred, some, none := v.fields["defer_loading"].truthy(), false, false
		for _, m := range v.fields["tools"].items {
			no := m.function().fields["defer_loading"].kind == 'f'
			some, none = some || !no, none || no
		}
		description := v.fields["description"].text
		if deferred {
			if description != "" {
				description += " "
			}
			description += "[deferred: use tool_search to discover functions]"
		}
		about.WriteString("\n{\"name\": " + museQuote(name) + `, "description": ` + museQuote(description))
		if deferred {
			about.WriteString(`, "has_deferred_functions": true`)
		}
		about.WriteString("}")
		for _, m := range v.fields["tools"].items {
			f := m.function()
			if eager := some && none && f.fields["defer_loading"].kind == 'f'; !deferred || eager {
				write(name+"."+f.fields["name"].text, f, !deferred && f.fields["defer_loading"].truthy())
			}
		}
	}
	recipients = museRecipients
	to := []string{`"self"`, `"commentary"`}
	if len(all) > 0 {
		tools = museToolsHead + about.String() + "\n// Function schemas" + functions.String() + museToolsTail
		recipients += museRecipientTool
		slices.Sort(names)
		for _, name := range slices.Compact(names) {
			to = append(to, `"`+museHead(name)+`"`)
		}
	}
	return tools, recipients + museRecipientUser + strings.Join(append(to, `"user"`), ", ") + ".", nil
}

// museReply reads the model's tokens from where the prompt ends, in the head of its first message.
type museReply struct {
	t      *tokenizer
	tools  []json.RawMessage
	names  []string        // of the tools as a head has them, or "space.*" for all in a namespace
	in     byte            // 'h' for the head of a message, 'b' for its body, or 0 for neither
	head   strings.Builder // who speaks, and to whom
	to     string
	body   strings.Builder // of a call
	held   string          // a character's first bytes
	spoke  map[bool]bool   // whether there was reasoning (true) or an answer before
	callID string          // what its calls' names start with
	calls  int
	done   bool // the model ended its turn
}

func (t *tokenizer) newMuseReply(c *chat) *museReply {
	return &museReply{t: t, tools: c.Tools, names: museNames(c.Tools), in: 'h', spoke: map[bool]bool{}, callID: "call_"}
}

// museNames gives the names that heads may have for tools that museTools took.
func museNames(tools []json.RawMessage) (names []string) {
	for _, raw := range tools {
		v, err := parseValue(raw)
		if err != nil {
			continue
		}
		if v.fields["type"].text == "namespace" {
			names = append(names, museHead(v.fields["name"].text)+".*")
		} else {
			names = append(names, museHead(v.function().fields["name"].text))
		}
	}
	return names
}

// museFormat is that of Muse Glimmer, sampled as its generation_config.json has it. Kept from thinking at all, it repeats the
// question or makes up what it could have looked up. Told to think the least, it takes 20 to 140 tokens, and then answers well.
func museFormat(t *tokenizer) format {
	return format{func(c *chat) ([]int, int, error) { return t.musePrompt(c, time.Now().Format(time.DateOnly)) },
		func(c *chat, callID string) replyReader {
			r := t.newMuseReply(c)
			r.callID = callID
			return r
		}, sampler{temperature: 1, topK: 64, topP: 0.95}, 256}
}

func (r *museReply) ended() bool     { return r.done }
func (r *museReply) reasoning() bool { return r.in == 'b' && r.to == "self" }
func (r *museReply) answering() bool { return r.in == 'b' && r.to != "self" }

// must ends a thought when there may be no more.
func (r *museReply) must(spent bool) int {
	if spent && r.reasoning() {
		return r.t.special[museMore]
	}
	return -1
}

// allows holds a head to those a message may be for: the user, a tool that was offered or, before and between calls, commentary;
// and itself, until thoughts are spent. Anybody else the model names gets its plans, which would then be read as the answer.
// With a grammar there are only thoughts and the answer.
func (r *museReply) allows(id int, spent, held bool) bool {
	name, special := r.t.names[id]
	switch {
	case r.in == 0:
		return !spent && !held || special && name == museStart
	case r.in == 'b':
		return !held || !r.t.ending(id)
	case special && name != museMessage:
		return false
	case special:
		name = ""
	default:
		name = r.t.piece(id)
	}
	head := r.head.String() + name
	if held && special && head == "" { // one that names nobody is for the user
		return true
	}
	fits := func(to string) bool {
		for _, start := range []string{" to=", "assistant to="} {
			if special && head == start+to || !special && strings.HasPrefix(start+to, head) {
				return true
			}
		}
		return false
	}
	if fits("user") || !spent && fits("self") {
		return true
	}
	if held || len(r.names) == 0 {
		return false
	}
	return fits("commentary") || slices.ContainsFunc(r.names, func(name string) bool {
		if !strings.HasSuffix(name, ".*") {
			return fits(name)
		}
		// Any function of a namespace, as some are only found with a search.
		_, to, _ := strings.Cut(head, "to=")
		space := strings.TrimSuffix(name, "*")
		return fits(space) && !special || strings.HasPrefix(to, space) && (len(to) > len(space) || !special) && !strings.ContainsAny(to, " \r\n")
	})
}

func (r *museReply) calling() bool {
	return r.in == 'b' && r.to != "self" && r.to != "commentary" && r.to != "user"
}

// add takes the next token, and gives what it completes, if anything.
func (r *museReply) add(id int) (d delta) {
	name, special := r.t.names[id]
	if !special {
		name = r.t.piece(id)
	}
	switch {
	case name == museStart && special:
		d = r.end()
		r.in = 'h'
		r.head.Reset()
	case name == museMessage && special && r.in == 'h':
		r.in, r.to = 'b', "user"
		if _, to, ok := strings.Cut(r.head.String(), "to="); ok {
			r.to = strings.TrimSpace(to)
		}
		r.body.Reset()
		if !r.calling() {
			if d = r.say("\n\n"); !r.spoke[r.to == "self"] { // only between two messages
				d = delta{}
			}
			r.spoke[r.to == "self"] = true
		}
	case special && (name == museMore || r.t.ending(id)):
		d = r.end()
		r.done = name != museMore
	case r.in == 'h':
		r.head.WriteString(name)
	case r.calling():
		r.body.WriteString(name)
	case r.in == 'b':
		var s string
		s, r.held = wholeRunes(r.held + name)
		d = r.say(s)
	}
	return d
}

// end gives what is left of a message when it stops, whether the model ended it or not.
func (r *museReply) end() (d delta) {
	if r.calling() {
		if call := parseAtem(r.body.String(), r.tools); call != nil {
			call.ID = r.callID + strconv.Itoa(r.calls)
			r.calls++
			d.call = call
		} else {
			d.content = strings.ToValidUTF8(r.body.String(), "\ufffd") // better seen than lost
		}
	} else if r.in == 'b' {
		d = r.say(r.held)
	}
	r.in, r.held = 0, ""
	return d
}

func (r *museReply) say(s string) delta {
	s = strings.ToValidUTF8(s, "\ufffd")
	if r.to == "self" {
		return delta{reasoning: s}
	}
	return delta{content: s}
}

var (
	atemPattern      = regexp.MustCompile(`(?s)^\s*<atem:function_calls>\s*<atem:invoke name="([^"]*)">(.*)</atem:invoke>\s*</atem:function_calls>\s*$`)
	atemParamPattern = regexp.MustCompile(`(?s)<atem:parameter name="([^"]*)">(.*?)</atem:parameter>`)
)

// parseAtem reads the body of a message to a tool, or gives nil if it isn't a call.
func parseAtem(body string, tools []json.RawMessage) *toolCall {
	m := atemPattern.FindStringSubmatch(strings.ToValidUTF8(body, "\ufffd"))
	if m == nil || strings.TrimSpace(m[1]) == "" {
		return nil
	}
	var names, texts []string
	for _, p := range atemParamPattern.FindAllStringSubmatch(m[2], -1) {
		names, texts = append(names, html.UnescapeString(p[1])), append(texts, p[2])
	}
	return newCall(html.UnescapeString(m[1]), names, texts, tools)
}
