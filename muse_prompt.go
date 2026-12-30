package main

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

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
		if err := p.message(&rest[i], rest[:i], more); err != nil {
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

// message writes one message, which comes after those of before. more tells whether the next is by the same speaker.
func (p *musePrompter) message(m *message, before []message, more bool) error {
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
			for _, x := range before { // the last call with the id: some callers use one again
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
