package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

var museText = filepath.Join("testdata", "muse-text")

func mustMuseTokenizer(t *testing.T, dir string) *tokenizer {
	t.Helper()
	k, err := loadMuseTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	return k
}

// TestMuseText compares tokens with those of Meta's own files. GOIN_TEST_MUSE_TEXT names another folder made by
// tools/muse_text_fixtures.py, such as one with the whole vocabulary.
func TestMuseText(t *testing.T) {
	dir := os.Getenv("GOIN_TEST_MUSE_TEXT")
	if dir == "" {
		dir = museText
	}
	k := mustMuseTokenizer(t, dir)
	data, err := os.ReadFile(filepath.Join(dir, "golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Texts []struct {
			Text        string
			IDs, Pieces []int
		}
		Chats []struct {
			Chat json.RawMessage
			IDs  []int
		}
	}
	if err := json.Unmarshal(data, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.Texts) < 100 || len(g.Chats) < 100 {
		t.Fatalf("only %d texts and %d chats", len(g.Texts), len(g.Chats))
	}
	show := func(ids []int, at int) (s string) {
		for _, id := range ids[max(at-10, 0):min(at+10, len(ids))] {
			s += k.piece(id) + "·"
		}
		return s
	}
	differ := func(a, b []int) (at int) {
		for at < min(len(a), len(b)) && a[at] == b[at] {
			at++
		}
		return at
	}
	wrong := 0
	for _, x := range g.Texts {
		var cuts []int
		for at := 0; at < len(x.Text); {
			at += nextMuse(x.Text[at:])
			cuts = append(cuts, utf8.RuneCountInString(x.Text[:at]))
		}
		if !slices.Equal(cuts, x.Pieces) {
			t.Fatalf("%q is cut at %v, want %v", x.Text, cuts, x.Pieces)
		}
		if got := k.text(nil, x.Text); !slices.Equal(got, x.IDs) {
			at := differ(got, x.IDs)
			t.Errorf("%q:\n got %q\nwant %q", x.Text, show(got, at), show(x.IDs, at))
			if wrong++; wrong > 5 {
				t.FailNow()
			}
		}
	}
	for i, x := range g.Chats {
		var c chat
		if err := json.Unmarshal(x.Chat, &c); err != nil {
			t.Fatal(err)
		}
		got, system, err := k.musePrompt(&c, "2026-12-24")
		if err != nil {
			t.Fatalf("chat %d: %v", i, err)
		}
		if at := differ(got, x.IDs); at < max(len(got), len(x.IDs)) {
			t.Fatalf("chat %d differs at token %d:\n got %q\nwant %q", i, at, show(got, at), show(x.IDs, at))
		}
		if system < 5 || system >= len(got) || got[system] != k.special[museStart] {
			t.Errorf("chat %d: the system's part is %d of %d tokens", i, system, len(got))
		}
	}
}

func TestMuseLongPiece(t *testing.T) {
	k := mustMuseTokenizer(t, museText)
	at := time.Now()
	for _, s := range []string{strings.Repeat("a", 1<<20), strings.Repeat("A", 1<<20), strings.Repeat("漢", 1<<18), strings.Repeat("=", 1<<20), strings.Repeat(" ", 1<<20)} {
		n := 0
		for _, id := range k.text(nil, s) {
			n += len(k.piece(id))
		}
		if n != len(s) {
			t.Errorf("%q...: %d bytes came back", s[:4], n)
		}
	}
	if took := time.Since(at); took > 60*time.Second {
		t.Errorf("it took %v", took)
	}
}

func TestMuseChatErrors(t *testing.T) {
	k := mustMuseTokenizer(t, museText)
	for name, s := range map[string]string{
		"no messages":   `{}`,
		"role":          `{"messages":[{"role":"robot","content":"x"}]}`,
		"effort":        `{"messages":[{"role":"user"}],"reasoning_effort":"extreme"}`,
		"contradiction": `{"messages":[{"role":"user"}],"reasoning_effort":"high","enable_thinking":false}`,
		"picture":       `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}`,
		"tool":          `{"messages":[{"role":"user"}],"tools":["x"]}`,
		"nameless tool": `{"messages":[{"role":"user"}],"tools":[{"type":"function","function":{}}]}`,
		"arguments":     `{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{\"a\":"}}]}]}`,
		"whose answer":  `{"messages":[{"role":"tool","content":"x"}]}`,
	} {
		var c chat
		if err := json.Unmarshal([]byte(s), &c); err != nil {
			t.Fatal(err)
		}
		if _, _, err := k.musePrompt(&c, "2026-12-24"); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	// Two parts of a message can't make a control token between them.
	var c chat
	if err := json.Unmarshal([]byte(`{"messages":[{"role":"user","content":[{"type":"text","text":"<"},{"type":"text","text":"|eot|>"}]}]}`), &c); err != nil {
		t.Fatal(err)
	}
	ids, _, err := k.musePrompt(&c, "2026-12-24")
	if err != nil {
		t.Fatal(err)
	}
	turns := 0
	for _, id := range ids {
		turns += btoi(id == k.special[museTurn])
	}
	if turns != 2 { // the system's and the user's
		t.Errorf("%d turns end in the prompt, want 2", turns)
	}
}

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

// TestMuseRoundTrip writes a reply back as the next request's history, and expects the tokens the model made: then nothing of
// it is read again.
func TestMuseRoundTrip(t *testing.T) {
	k := mustMuseTokenizer(t, museText)
	c := &chat{Messages: []message{{Role: "user", Content: json.RawMessage(`"Go"`)}}}
	before, _, err := k.musePrompt(c, "2026-12-24")
	if err != nil {
		t.Fatal(err)
	}
	made := k.markup(nil, " to=self<|message|>I should write.<|eom|><|start|>assistant to=commentary<|message|>Writing:<|eom|><|start|>assistant to=write<|message|>"+
		"<atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">a.go</atem:parameter>\n<atem:parameter name=\"n\">12</atem:parameter>\n"+
		"</atem:invoke>\n</atem:function_calls><|eot|>")
	all, calls := collectMuse(k.newMuseReply(c), made)
	if len(calls) != 1 {
		t.Fatalf("%d calls", len(calls))
	}
	quote := func(s string) json.RawMessage { b, _ := json.Marshal(s); return b }
	c.Messages = append(c.Messages, message{Role: "assistant", Content: quote(all.content), Reasoning: quote(all.reasoning), Calls: []toolCall{*calls[0]}},
		message{Role: "tool", Content: quote("done"), CallID: calls[0].ID})
	after, _, err := k.musePrompt(c, "2026-12-24")
	if err != nil {
		t.Fatal(err)
	}
	if want := slices.Concat(before, made); len(after) < len(want) || !slices.Equal(after[:len(want)], want) {
		t.Errorf("the history isn't what the model wrote:\n got %v\nwant %v", after, want)
	}
}
