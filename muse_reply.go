package main

import (
	"encoding/json"
	"slices"
	"strconv"
	"strings"
	"time"
)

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

// only gives what allows takes in a head, or where no thought may follow. To ask allows for every token takes 50 ms.
func (r *museReply) only(spent, held bool) (ids []int) {
	if r.in == 0 && (spent || held) {
		return []int{r.t.special[museStart]}
	}
	if r.in != 'h' {
		return nil
	}
	if id := r.t.special[museMessage]; r.allows(id, spent, held) {
		ids = append(ids, id)
	}
	names := []string{"user"}
	if !spent {
		names = append(names, "self")
	}
	if !held && len(r.names) > 0 {
		names = append(append(names, "commentary"), r.names...)
	}
	head := r.head.String()
	for _, start := range []string{" to=", "assistant to="} {
		for _, name := range names {
			space := strings.HasSuffix(name, ".*")
			whole := start + strings.TrimSuffix(name, "*")
			if rest, ok := strings.CutPrefix(whole, head); ok {
				for n := 1; n <= len(rest); n++ {
					if id, ok := r.t.ranks[rest[:n]]; ok {
						ids = append(ids, id)
					}
				}
			}
			if !space || !strings.HasPrefix(head, whole) && !strings.HasPrefix(whole, head) {
				continue
			}
			rest := whole[min(len(head), len(whole)):] // any function of a namespace may follow this
			for id, piece := range r.t.pieces {
				if more, ok := strings.CutPrefix(piece, rest); ok && more != "" && !strings.ContainsAny(more, " \r\n") {
					ids = append(ids, id)
				}
			}
		}
	}
	slices.Sort(ids)
	return slices.Compact(ids)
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
