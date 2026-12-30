package main

import (
	"encoding/json"
	"maps"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// collectMuse feeds a reply its tokens until it is done, as the server does, and joins what comes out.
func collectMuse(r *museReply, ids []int) (all delta, calls []*toolCall) {
	take := func(d delta) {
		all.reasoning += d.reasoning
		all.content += d.content
		if d.call != nil {
			calls = append(calls, d.call)
		}
	}
	for _, id := range ids {
		if take(r.add(id)); r.done {
			break
		}
	}
	if !r.done {
		take(r.end())
	}
	return all, calls
}

func TestMuseReply(t *testing.T) {
	k := mustMuseTokenizer(t, museText)
	tools := []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"write","parameters":{"properties":{
		"path":{"type":"string"},"n":{"type":"integer"},"any":{}}}}}`),
		json.RawMessage(`{"type":"namespace","name":"web","tools":[{"name":"get","parameters":{"properties":{"page":{"type":"string"}}}}]}`)}
	call := func(name, inner string) string {
		return ` to=` + name + `<|message|><atem:function_calls>
<atem:invoke name="` + name + `">
` + inner + `</atem:invoke>
</atem:function_calls>`
	}
	const next = "<|eom|><|start|>assistant"
	for _, x := range []struct {
		name, out          string
		reasoning, content string
		calls              []string
		open               bool // the model didn't end it
	}{
		{name: "plain", out: " to=self<|message|>I think 🙂." + next + " to=user<|message|>Hé 漢字<|eot|>", reasoning: "I think 🙂.", content: "Hé 漢字"},
		{name: "to nobody", out: "<|message|>Hello<|eot|>", content: "Hello"},
		{name: "cut off in thought", out: " to=self<|message|>Well", reasoning: "Well", open: true},
		{name: "cut off in a head", out: " to=se", open: true},
		{name: "two thoughts", out: " to=self<|message|>a" + next + " to=self<|message|>b" + next + " to=user<|message|>c<|end_of_text|>", reasoning: "a\n\nb", content: "c"},
		{name: "a word and an answer", out: " to=commentary<|message|>Wait." + next + " to=user<|message|>Done.<|eot|>", content: "Wait.\n\nDone."},
		{name: "calls", out: " to=commentary<|message|>Now:" + next + call("write", `<atem:parameter name="path">75001</atem:parameter>
<atem:parameter name="n">3</atem:parameter>
<atem:parameter name="any">{"b":1, "a":[]}</atem:parameter>
`) + next + call("web.get", `<atem:parameter name="page"> 7
</atem:parameter>
<atem:parameter name="a&quot;b">x</atem:parameter>
`) + "<|eot|>", content: "Now:", calls: []string{`write {"path": "75001", "n": 3, "any": {"b": 1, "a": []}}`, `web.get {"page": " 7\n", "a\"b": "x"}`}},
		{name: "a call of nothing", out: call("a", "") + "<|eot|>", calls: []string{`a {}`}},
		{name: "not a call", out: " to=write<|message|>hm<|eot|>", content: "hm"},
		{name: "a call cut off", out: " to=write<|message|><atem:function_calls>\n<atem:inv", content: "<atem:function_calls>\n<atem:inv", open: true},
	} {
		r := k.newMuseReply(&chat{Tools: tools})
		all, calls := collectMuse(r, k.markup(nil, x.out))
		var got []string
		for _, call := range calls {
			var args string
			if err := json.Unmarshal(call.Function.Arguments, &args); err != nil || !json.Valid([]byte(args)) {
				t.Errorf("%s: the arguments are %s", x.name, call.Function.Arguments)
			}
			got = append(got, call.Function.Name+" "+args)
		}
		if all.reasoning != x.reasoning || all.content != x.content || !slices.Equal(got, x.calls) || r.done == x.open {
			t.Errorf("%s: got reasoning %q, content %q, calls %q, done %v", x.name, all.reasoning, all.content, got, r.done)
		}
	}
	// What only looks like control tokens is text, and a character comes whole.
	r := k.newMuseReply(&chat{})
	for _, id := range append(k.markup(nil, " to=user<|message|>"), k.text(nil, "<|eot|> 👩‍👩‍👧é")...) {
		if d := r.add(id); strings.Contains(d.content, "\ufffd") {
			t.Errorf("a broken character: %q", d.content)
		}
	}
	if r.done {
		t.Error("took text for a control token")
	}
}

// TestMuseHeads has every token tried wherever a head is held to something, and walks through all heads that can come of it.
func TestMuseHeads(t *testing.T) {
	k := mustMuseTokenizer(t, museText)
	const thought = " to=self<|message|>a<|eom|><|start|>"
	for _, x := range []struct {
		spent bool
		start string // what the reply has so far
		want  []string
	}{
		// A head that names nobody is for the user.
		{true, "", []string{"", " to=user", "assistant to=user"}},
		{false, "", []string{"", " to=self", " to=user", "assistant to=self", "assistant to=user"}},
		{true, thought, []string{"", " to=user", "assistant to=user"}},
	} {
		found := map[string]bool{}
		var walk func(ids []int)
		walk = func(ids []int) {
			r := k.newMuseReply(&chat{})
			for _, id := range slices.Concat(k.markup(nil, x.start), ids) {
				r.add(id)
			}
			for id := range k.pieces {
				if r.allows(id, x.spent, true) {
					walk(append(slices.Clone(ids), id))
				}
			}
			for id, name := range k.names {
				if r.allows(id, x.spent, true) {
					found[r.head.String()] = true
					if name != museMessage {
						t.Errorf("%s in a head", name)
					}
				}
			}
		}
		walk(nil)
		if got := slices.Sorted(maps.Keys(found)); !slices.Equal(got, x.want) {
			t.Errorf("spent %v after %q: heads %q", x.spent, x.start, slices.Sorted(maps.Keys(found)))
		}
	}
	r := k.newMuseReply(&chat{})
	for _, id := range k.markup(nil, " to=self<|message|>a<|eom|>") {
		r.add(id)
	}
	for id := range 1 + slices.Max(slices.Collect(maps.Keys(k.names))) {
		if r.allows(id, true, false) != (id == k.special[museStart]) {
			t.Errorf("after a thought, token %d (%q): allowed %v", id, k.piece(id), r.allows(id, true, false))
		}
	}
	// Without a grammar a head has to name somebody there is, and of the tools one that was offered.
	tools := []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"selfie"}}`), json.RawMessage(`{"type":"namespace","name":"web","tools":[{"name":"find"}]}`)}
	const never, always, thinking, offered = 0, 1, 2, 3 // when a head is allowed
	for text, when := range map[string]int{" to=user": always, "assistant to=user": always, " to=self": thinking, "assistant to=self": thinking,
		" to=commentary": offered, " to=selfie": offered, " to=web.find": offered, " to=web.other": offered,
		"": never, "assistant": never, " to=": never, " to": never, " to=s": never, " to=plan": never, " to=web.": never, " to=web.a b": never,
		" to=user, briefly": never, " to:self to=user": never, " Need a short reply to=user": never} {
		for _, spent := range []bool{false, true} {
			for _, with := range [][]json.RawMessage{nil, tools} {
				r := k.newMuseReply(&chat{Tools: with})
				allowed := true
				for _, id := range append(k.text(nil, text), k.special[museMessage]) {
					allowed = allowed && r.allows(id, spent, false)
					r.add(id)
				}
				if want := when == always || when == thinking && !spent || when == offered && with != nil; allowed != want {
					t.Errorf("a head %q, thoughts spent %v, %d tools: allowed %v", text, spent, len(with), allowed)
				}
			}
		}
	}
}

// TestMuseOnly holds only to what allows takes of all tokens, along random heads.
func TestMuseOnly(t *testing.T) {
	k := mustMuseTokenizer(t, museText)
	tools := []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"selfie"}}`), json.RawMessage(`{"type":"namespace","name":"web","tools":[{"name":"find"}]}`)}
	ids := slices.Sorted(maps.Keys(k.names))
	for id := range k.pieces {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	random := rand.New(rand.NewPCG(1, 2))
	for i := range 160 {
		spent, held, c := i&1 > 0, i&2 > 0, &chat{}
		if i&4 > 0 {
			c.Tools = tools
		}
		r := k.newMuseReply(c)
		if i&8 > 0 {
			for _, id := range k.markup(nil, []string{" to=self<|message|>a<|eom|>", " to=web."}[i>>4&1]) {
				r.add(id)
			}
		}
		for range 12 {
			var want []int
			for _, id := range ids {
				if r.allows(id, spent, held) {
					want = append(want, id)
				}
			}
			got := r.only(spent, held)
			if got == nil && (r.in == 'b' || len(want) == len(ids)) {
				break
			}
			if !slices.Equal(got, want) {
				t.Fatalf("after %q, spent %v, held %v, %d tools: %d tokens, want %d", r.head.String(), spent, held, len(c.Tools), len(got), len(want))
			}
			if len(want) == 0 {
				break
			}
			r.add(want[random.IntN(len(want))])
		}
	}
}
