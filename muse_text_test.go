package main

import (
	"encoding/json"
	"fmt"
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

// TestMuseToolIDTwice expects a tool's answer to keep the name of the call before it when a later call has the same id, so that a chat
// that goes on begins with the same tokens.
func TestMuseToolIDTwice(t *testing.T) {
	k := mustMuseTokenizer(t, museText)
	turn := func(name, id string) string {
		return `,{"role":"assistant","tool_calls":[{"id":"` + id + `","type":"function","function":{"name":"` + name + `","arguments":"{}"}}]},{"role":"tool","tool_call_id":"` + id + `","content":"x"}`
	}
	prompt := func(messages string) string {
		var c chat
		if err := json.Unmarshal([]byte(`{"messages":[{"role":"user","content":"Go"}`+messages+`]}`), &c); err != nil {
			t.Fatal(err)
		}
		ids, _, err := k.musePrompt(&c, "2026-12-24")
		if err != nil {
			t.Fatal(err)
		}
		return fmt.Sprint(ids[:len(ids)-1]) // without the start of the reply
	}
	one := strings.TrimSuffix(prompt(turn("read", "1")), "]")
	two := prompt(turn("read", "1") + turn("write", "1"))
	if !strings.HasPrefix(two, one[:strings.LastIndex(one, " ")]) {
		t.Errorf("a later call changed what came before it:\n%s\n%s", one, two)
	}
	if two != prompt(turn("read", "1")+turn("write", "2")) {
		t.Error("the answers don't have the names they have with an id each")
	}
}
