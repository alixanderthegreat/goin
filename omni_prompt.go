package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

const (
	resultOpen  = "<tool_response>"
	resultClose = "</tool_response>"
	soundOpen   = "<|audio_start|>"
	soundClose  = "<|audio_end|>"
)

// loadOmniTokenizer reads MiniCPM-o's tokenizer.json. It has the pattern of the small Qwen3 models.
func loadOmniTokenizer(path string) (*tokenizer, error) {
	t, err := loadByteTokenizer(path, func(s string) int { return nextBy(s, unicode.IsLetter) })
	if err != nil {
		return nil, err
	}
	if err := t.controls(path, imStart, imEnd, endOfText, thinkOpen, thinkClose, callOpen, callClose, resultOpen, resultClose, soundOpen, soundClose,
		sceneOpen, sceneClose, sliceOpen, sliceClose, numberOpen, numberClose, spokenStart); err != nil {
		return nil, err
	}
	t.ends = []int{t.special[imEnd], t.special[endOfText]}
	return t, nil
}

// omniFormat is that of MiniCPM-o 5.5's chat_template.jinja, for text.
func omniFormat(t *tokenizer) format {
	return format{t.omniPrompt, func(c *chat, callID string) replyReader {
		r := &omniReply{reply: t.newReply(c)}
		r.callID, r.thinking, r.spoken = callID, omniThinks(c), c.spoken
		return r
	}, sampler{temperature: 0.6, topK: 20, topP: 0.95}, 0}
}

// omniThinks tells whether the model is to reason first. As its generation_config.json has it, only when asked.
func omniThinks(c *chat) bool {
	effort, _ := c.effort()
	return effort != "off" && (c.Thinking != nil || c.Effort != "")
}

// omniWriter writes a chat as tokens. The text between two control tokens is tokenized as one, as the reference does it. What a
// message says stays text: there the reference would make control tokens of their names.
type omniWriter struct {
	t        *tokenizer
	ids      []int
	open     strings.Builder
	pictures pictures
	seen     int // pictures so far
}

// The marks of what is seen. A picture has a number, from 0 on, and a video's frame has none.
const (
	sceneOpen, sceneClose   = "<image>", "</image>"
	sliceOpen, sliceClose   = "<slice>", "</slice>"
	numberOpen, numberClose = "<image_id>", "</image_id>"
)

// The marks around words that are to be heard.
const (
	spokenStart = "<|tts_bos|>"
	spokenEnd   = "<|tts_eos|>"
)

func (t *tokenizer) sceneMarks() marks {
	return marks{t.special[sceneOpen], t.special[sceneClose], t.special[sliceOpen], t.special[sliceClose], t.text(nil, "\n")[0]}
}

func (w *omniWriter) say(all []part) {
	for _, x := range all {
		switch {
		case x.video != nil:
			for i, p := range x.video.pairs {
				if i > 0 {
					w.text("\n")
				}
				w.show(p)
			}
		case x.picture == nil:
			w.text(x.text)
		case x.picture.scene != nil:
			w.markup(numberOpen + strconv.Itoa(w.seen) + numberClose)
			w.seen++
			w.show(x.picture)
		default:
			w.markup(soundOpen)
			w.show(x.picture)
			w.markup(soundClose)
		}
	}
}

func (w *omniWriter) show(p *picture) {
	w.flush()
	w.pictures[p.id] = p
	for i := range p.cols {
		w.ids = append(w.ids, p.id+i)
	}
}

func (w *omniWriter) text(s string) { w.open.WriteString(s) }

func (w *omniWriter) flush() {
	w.ids = w.t.text(w.ids, norm.NFC.String(w.open.String()))
	w.open.Reset()
}

// markup is for the template's own words.
func (w *omniWriter) markup(s string) {
	for s != "" {
		at, name := w.t.control(s)
		w.text(s[:at])
		if name == "" {
			return
		}
		w.flush()
		w.ids, s = append(w.ids, w.t.special[name]), s[at+len(name):]
	}
}

const omniTools = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n" +
	"<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n" +
	"This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n" +
	"Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within " +
	"<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function " +
	"call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question " +
	"like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"

// omniPrompt gives the tokens of a chat up to where the model's reply starts. system is the length of the part before the first
// message that isn't the system's.
func (t *tokenizer) omniPrompt(c *chat) (ids []int, system int, err error) {
	if _, err := c.effort(); err != nil {
		return nil, 0, err
	}
	all := orderResults(c.Messages)
	c.pictures = pictures{}
	contents, texts := make([][]part, len(all)), make([]string, len(all)) // a text is that of a message that is all text
	for i, m := range all {
		if contents[i], err = omniParts(m.Content, c.eyes); err != nil {
			return nil, 0, fmt.Errorf("message %d: %w", i, err)
		}
		switch says := contents[i]; {
		case len(says) == 1 && says[0].said():
			texts[i] = says[0].text
		case len(says) > 0 && m.Role != "user" && m.Role != "system" && m.Role != "developer":
			return nil, 0, fmt.Errorf("message %d: a sound or a picture from the %s", i, m.Role)
		case m.Role != "user" && slices.ContainsFunc(says, func(x part) bool { return x.video != nil || x.picture != nil && x.picture.scene != nil }):
			return nil, 0, fmt.Errorf("message %d: a picture from the %s", i, m.Role)
		}
	}
	// The template takes one system message, the first. Several at the start become one.
	var said []part
	first := 0
	for ; first < len(all) && (all[first].Role == "system" || all[first].Role == "developer"); first++ {
		if len(said) > 0 && len(contents[first]) > 0 {
			said = append(said, part{text: "\n\n"})
		}
		said = append(said, contents[first]...)
	}
	w := &omniWriter{t: t, pictures: c.pictures}
	if err := w.system(said, first > 0, c.Tools); err != nil {
		return nil, 0, err
	}
	w.flush()
	system = len(w.ids)

	// Only the reasoning after the last question is shown again.
	last := -1
	for i, m := range all {
		if m.Role == "user" && !(strings.HasPrefix(texts[i], resultOpen) && strings.HasSuffix(texts[i], resultClose)) {
			last = i
		}
	}
	if last < 0 {
		return nil, 0, errors.New("no message of the user's")
	}
	for i := first; i < len(all); i++ {
		switch m := &all[i]; m.Role {
		case "user":
			w.markup(imStart + "user\n")
			w.say(contents[i])
			w.markup(imEnd + "\n")
		case "assistant":
			if err := w.reply(m, texts[i], i > last); err != nil {
				return nil, 0, fmt.Errorf("message %d: %w", i, err)
			}
		case "tool":
			if i == first || all[i-1].Role != "tool" {
				w.markup(imStart + "user")
			}
			w.markup("\n" + resultOpen + "\n")
			w.text(texts[i])
			w.markup("\n" + resultClose)
			if i == len(all)-1 || all[i+1].Role != "tool" {
				w.markup(imEnd + "\n")
			}
		case "system", "developer":
			return nil, 0, fmt.Errorf("message %d is the system's: this model takes those only at the start", i)
		default:
			return nil, 0, fmt.Errorf("message %d has the role %q", i, m.Role)
		}
	}
	w.markup(imStart + "assistant\n" + thinkOpen + "\n")
	if !omniThinks(c) {
		w.markup("\n" + thinkClose + "\n\n")
	}
	if c.spoken {
		w.markup(spokenStart)
	}
	w.flush()
	return w.ids, system, nil
}

// system writes the system's message, if there is one, and what the model may call.
func (w *omniWriter) system(said []part, any bool, tools []json.RawMessage) error {
	if len(tools) == 0 {
		if any {
			w.markup(imStart + "system\n")
			w.say(said)
			w.markup(imEnd + "\n")
		}
		return nil
	}
	w.markup(imStart + "system\n# Tools\n\nYou have access to the following functions:\n\n<tools>")
	for i, raw := range tools {
		v, err := parseValue(raw)
		if err != nil || v.kind != '{' {
			return fmt.Errorf("tool %d isn't a JSON object", i)
		}
		w.text("\n" + v.String())
	}
	w.markup(omniTools)
	if len(said) > 0 {
		w.text("\n\n")
		w.say(said)
	}
	w.markup(imEnd + "\n")
	return nil
}

// reply writes an earlier reply of the model's.
func (w *omniWriter) reply(m *message, said string, reasoned bool) error {
	raw := m.Reasoning
	if raw == nil {
		raw = m.Reasoning2
	}
	reasoning, err := reasoningText(raw)
	if err != nil {
		return fmt.Errorf("the reasoning: %w", err)
	}
	if v, _ := parseValue(raw); raw == nil || v.kind == 'n' { // it may be in what was said
		if before, _, ok := strings.Cut(said, thinkClose); ok {
			reasoning = before
			if at := strings.LastIndex(before, thinkOpen); at >= 0 {
				reasoning = before[at+len(thinkOpen):]
			}
			said = strings.TrimLeft(said[strings.LastIndex(said, thinkClose)+len(thinkClose):], "\n")
		}
	}
	reasoning = strings.TrimFunc(reasoning, pySpace)
	w.markup(imStart + "assistant\n" + thinkOpen + "\n")
	if reasoned && reasoning != "" {
		w.text(reasoning)
	}
	w.markup("\n" + thinkClose + "\n\n")
	w.text(said)
	for i, call := range m.Calls {
		if i > 0 {
			w.text("\n")
		} else if strings.TrimFunc(said, pySpace) != "" {
			w.text("\n\n")
		}
		args, err := callArguments(&call)
		if err != nil {
			return fmt.Errorf("the call of %s: %w", call.Function.Name, err)
		}
		w.markup(callOpen)
		w.text("\n<function=" + call.Function.Name + ">\n")
		for _, x := range args {
			for _, k := range x.keys {
				w.text("<parameter=" + k + ">\n" + omniArgument(x.fields[k]) + "\n</parameter>\n")
			}
		}
		w.text("</function>\n")
		w.markup(callClose)
	}
	w.markup(imEnd + "\n")
	return nil
}

// omniArgument writes an argument as the template does: a list or an object as JSON, anything else as Python prints it.
func omniArgument(v value) string {
	switch v.kind {
	case '"':
		return v.text
	case 'n':
		return "None"
	}
	switch s := v.String(); s {
	case "true":
		return "True"
	case "false":
		return "False"
	default:
		return s
	}
}

// omniParts gives what a message says, its parts a line each, trimmed as one text. Text that isn't cut by a sound is one part.
func omniParts(raw json.RawMessage, e eyes) (all []part, err error) {
	some, err := parts(raw, e)
	if err != nil {
		return nil, err
	}
	for i, x := range some {
		if i > 0 {
			all = append(all, part{text: "\n"})
		}
		all = append(all, x)
	}
	joined := all[:0:0]
	for _, x := range all {
		if n := len(joined); x.said() && n > 0 && joined[n-1].said() {
			joined[n-1].text += x.text
		} else {
			joined = append(joined, x)
		}
	}
	if n := len(joined); n > 0 {
		if joined[0].said() {
			joined[0].text = strings.TrimLeftFunc(joined[0].text, pySpace)
		}
		if joined[n-1].said() {
			joined[n-1].text = strings.TrimRightFunc(joined[n-1].text, pySpace)
		}
	}
	return slices.DeleteFunc(joined, func(x part) bool { return x.said() && x.text == "" }), nil
}

// omniReply reads a reply. The empty lines between its parts belong to none of them.
type omniReply struct {
	*reply
	blank  string // line ends that are dropped if nothing follows them in their part
	inside bool   // the answer has begun
	spoken bool   // it is heard, and ends where its words do
}

func (r *omniReply) add(id int) delta {
	if r.t.names[id] == spokenEnd && !r.calling {
		if r.spoken {
			d := r.end()
			r.done = true
			return d
		}
		return delta{} // what follows words that are to be heard, which the model writes after a spoken question too
	}
	d := r.reply.add(id)
	if d.call != nil {
		r.blank = ""
		return d
	}
	if d.reasoning != "" {
		d.reasoning = r.hold(d.reasoning)
	}
	if r.t.special[thinkClose] == id && !r.thinking {
		r.blank = ""
	}
	if d.content != "" {
		if !r.inside {
			d.content = strings.TrimLeft(d.content, "\n")
			r.inside = d.content != ""
		}
		d.content = r.hold(d.content)
	}
	if r.done {
		d.content += r.blank
		r.blank = ""
	}
	return d
}

// speaks tells whether a token that comes next is a word to be heard.
func (r *omniReply) speaks(id int) bool {
	_, special := r.t.names[id]
	return r.spoken && !special && !r.calling && !r.thinking
}

// hold gives s without the line ends it ends in, after those that were held before.
func (r *omniReply) hold(s string) string {
	text := strings.TrimRight(s, "\n")
	if text == "" {
		r.blank += s
		return ""
	}
	text, r.blank = r.blank+text, s[len(text):]
	return text
}

func (r *omniReply) end() delta {
	d := r.reply.end()
	if r.thinking {
		d.reasoning = r.blank + d.reasoning
	} else {
		d.content = r.blank + d.content
	}
	r.blank = ""
	return d
}
