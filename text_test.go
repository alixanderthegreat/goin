package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

func mustTokenizer(t *testing.T, dir string) *tokenizer {
	t.Helper()
	k, err := loadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	return k
}

// TestText compares tokens with those of Qwen's own code. GOIN_TEST_TEXT names another folder made by
// tools/text_fixtures.py, such as one with the whole vocabulary.
func TestText(t *testing.T) {
	dir := os.Getenv("GOIN_TEST_TEXT")
	if dir == "" {
		dir = filepath.Join("testdata", "text")
	}
	k := mustTokenizer(t, dir)
	checkText(t, dir, k, k.prompt, func(s string) string { return s }, 100)
}

// checkText compares with a golden.json of at least so many texts and chats. normal is what the reference does to a text first.
func checkText(t *testing.T, dir string, k *tokenizer, prompt func(*chat) ([]int, int, error), normal func(string) string, least int) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, "golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Texts []struct {
			Text        string
			IDs, Markup []int
		}
		Chats []struct {
			Chat json.RawMessage
			IDs  []int
		}
	}
	if err := json.Unmarshal(data, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.Texts) < least || len(g.Chats) < least {
		t.Fatalf("only %d texts and %d chats", len(g.Texts), len(g.Chats))
	}
	wrong := 0
	for _, x := range g.Texts {
		if got := k.text(nil, normal(x.Text)); !slices.Equal(got, x.IDs) {
			t.Errorf("%q: got %v, want %v", x.Text, got, x.IDs)
			wrong++
		}
		if got := k.markup(nil, normal(x.Text)); !slices.Equal(got, x.Markup) {
			t.Errorf("%q as markup: got %v, want %v", x.Text, got, x.Markup)
			wrong++
		}
		var b strings.Builder
		for _, id := range x.IDs {
			b.WriteString(k.piece(id))
		}
		if b.String() != normal(x.Text) {
			t.Errorf("%q came back as %q", x.Text, b.String())
		}
		if wrong > 5 {
			t.FailNow()
		}
	}
	for i, x := range g.Chats {
		var c chat
		if err := json.Unmarshal(x.Chat, &c); err != nil {
			t.Fatal(err)
		}
		got, system, err := prompt(&c)
		if err != nil {
			t.Fatalf("chat %d: %v", i, err)
		}
		if !slices.Equal(got, x.IDs) {
			at := 0
			for at < min(len(got), len(x.IDs)) && got[at] == x.IDs[at] {
				at++
			}
			show := func(ids []int) (s string) {
				for _, id := range ids[max(at-10, 0):min(at+10, len(ids))] {
					s += k.piece(id) + "·"
				}
				return s
			}
			t.Fatalf("chat %d differs at token %d:\n got %q\nwant %q", i, at, show(got), show(x.IDs))
		}
		if system > 0 && system < 5 || system >= len(got) || got[system] != k.special[imStart] {
			t.Errorf("chat %d: the system's part is %d of %d tokens", i, system, len(got))
		}
	}
}

// TestLongPiece expects time to grow with the length and not its square: anyone can send a megabyte of one letter.
func TestLongPiece(t *testing.T) {
	k := mustTokenizer(t, filepath.Join("testdata", "text"))
	for _, s := range []string{strings.Repeat("a", 1<<20), strings.Repeat("=", 1<<20), strings.Repeat(" ", 1<<20), strings.Repeat("ab", 1<<19)} {
		at := time.Now()
		ids := k.text(nil, s)
		n := 0
		for _, id := range ids {
			n += len(k.piece(id))
		}
		if n != len(s) {
			t.Errorf("%q...: %d bytes came back", s[:4], n)
		}
		if took := time.Since(at); took > 20*time.Second {
			t.Errorf("%q...: %v", s[:4], took)
		}
	}
}

func TestChatErrors(t *testing.T) {
	k := mustTokenizer(t, filepath.Join("testdata", "text"))
	for name, s := range map[string]string{
		"no messages":     `{}`,
		"role":            `{"messages":[{"role":"robot","content":"x"}]}`,
		"effort":          `{"messages":[{"role":"user"}],"reasoning_effort":"extreme"}`,
		"contradiction":   `{"messages":[{"role":"user"}],"reasoning_effort":"high","enable_thinking":false}`,
		"contradiction 2": `{"messages":[{"role":"user"}],"reasoning_effort":"off","enable_thinking":true}`,
		"picture":         `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}`,
		"tool":            `{"messages":[{"role":"user"}],"tools":["x"]}`,
		"arguments":       `{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{\"a\":"}}]}]}`,
		"arguments 2":     `{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"[1]"}}]}]}`,
		"arguments 3":     `{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"7"}}]}]}`,
	} {
		var c chat
		if err := json.Unmarshal([]byte(s), &c); err != nil {
			t.Fatal(err)
		}
		if _, _, err := k.prompt(&c); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// collect feeds a reply its tokens, and joins what comes out.
func collect(r replyReader, ids []int) (all delta, calls []*toolCall) {
	take := func(d delta) {
		all.reasoning += d.reasoning
		all.content += d.content
		if d.call != nil {
			calls = append(calls, d.call)
		}
	}
	for _, id := range ids {
		take(r.add(id))
	}
	if !r.ended() {
		take(r.end())
	}
	return all, calls
}

func TestReply(t *testing.T) {
	k := mustTokenizer(t, filepath.Join("testdata", "text"))
	tools := []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"write","parameters":{"properties":{
		"path":{"type":"string"},"n":{"type":"integer"},"on":{"type":["null","boolean"]},"x":{"anyOf":[{"type":"null"},{"type":"number"}]},"any":{}}}}}`)}
	off := false
	for _, x := range []struct {
		name, out          string
		off                bool
		reasoning, content string
		calls              []string
		open               bool // the model didn't end it
	}{
		{name: "plain", out: "I think 🙂.</think>Hé 漢字<|im_end|>", reasoning: "I think 🙂.", content: "Hé 漢字"},
		{name: "no thinking", out: "Hello<|im_end|>", off: true, content: "Hello"},
		{name: "cut off in thought", out: "Well", reasoning: "Well", open: true},
		{name: "a call", out: "</think>Now:<tool_call>\n<function=write>\n<parameter=path>\n75001\n</parameter>\n<parameter=n>\n3.0\n</parameter>\n" +
			"<parameter=on>\ntrue\n</parameter>\n<parameter=x>\nmany\n</parameter>\n<parameter=any>\n{\"b\":1, \"a\":[]}\n</parameter>\n</function>\n</tool_call><|im_end|>",
			content: "Now:", calls: []string{`write {"path": "75001", "n": 3, "on": true, "x": "many", "any": {"b": 1, "a": []}}`}},
		{name: "two calls", out: "</think><tool_call>\n<function=a>\n</function>\n</tool_call><tool_call>\n<function=write>\n<parameter=path>\nx\n\ny\n</parameter>\n" +
			"</function>\n</tool_call><|im_end|>", calls: []string{`a {}`, `write {"path": "x\n\ny"}`}},
		{name: "not a call", out: "</think><tool_call>\nhm</tool_call><|im_end|>", content: "<tool_call>\nhm</tool_call>"},
		{name: "a call cut off", out: "</think>a<tool_call>\n<function=write>", content: "a<tool_call>\n<function=write>", open: true},
		{name: "a call in thought", out: "a<tool_call>b</think>c<|im_end|>", reasoning: "a<tool_call>b", content: "c"},
	} {
		c := &chat{Tools: tools}
		if x.off {
			c.Thinking = &off
		}
		r := k.newReply(c)
		all, calls := collect(r, k.markup(nil, x.out))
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
	r := k.newReply(&chat{Thinking: &off})
	for _, id := range k.text(nil, "<tool_call> <|im_end|> 👩‍👩‍👧é") {
		if d := r.add(id); strings.Contains(d.content, "\ufffd") {
			t.Errorf("a broken character: %q", d.content)
		}
	}
	if r.done || r.calling {
		t.Error("took text for a control token")
	}
}

// TestRoundTrip writes a reply back as the next request's history, and expects the tokens the model made: then
// nothing of it is read again.
func TestRoundTrip(t *testing.T) {
	k := mustTokenizer(t, filepath.Join("testdata", "text"))
	c := &chat{Messages: []message{{Role: "user", Content: json.RawMessage(`"Go"`)}}}
	before, _, err := k.prompt(c)
	if err != nil {
		t.Fatal(err)
	}
	made := k.text(nil, "I should write.")
	made = append(k.markup(made, thinkClose), k.text(nil, "Writing:")...)
	made = k.markup(made, callOpen+"\n")
	made = k.text(made, "<function=write>\n<parameter=path>\na.go\n</parameter>\n<parameter=n>\n12\n</parameter>\n</function>\n")
	made = k.markup(made, callClose+imEnd)
	all, calls := collect(k.newReply(c), made)
	quote := func(s string) json.RawMessage { b, _ := json.Marshal(s); return b }
	c.Messages = append(c.Messages, message{Role: "assistant", Content: quote(all.content), Reasoning: quote(all.reasoning), Calls: []toolCall{*calls[0]}},
		message{Role: "tool", Content: quote("done"), CallID: calls[0].ID})
	after, _, err := k.prompt(c)
	if err != nil {
		t.Fatal(err)
	}
	if want := slices.Concat(before, made); len(after) < len(want) || !slices.Equal(after[:len(want)], want) {
		t.Errorf("the history isn't what the model wrote:\n got %v\nwant %v", after, want)
	}
}
