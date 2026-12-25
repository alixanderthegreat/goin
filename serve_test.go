package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// script is an engine that says what it is told to after a prompt, whatever the prompt is.
type script struct {
	mu    sync.Mutex
	vocab int
	says  []int
	at    int
	pos   int
	pause chan struct{} // if set, a step waits for it or its close
	err   error
	shown pictures
}

func (e *script) feed(ctx context.Context, ids []int, want bool) ([]float32, int, error) {
	if e.pause != nil && len(ids) == 1 {
		<-e.pause
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.err != nil {
		return nil, 0, e.err
	}
	if len(ids) > 1 {
		e.at = 0
	}
	e.pos += len(ids)
	logits := make([]float32, e.vocab)
	if e.at < len(e.says) {
		logits[e.says[e.at]] = 100
	}
	if want {
		e.at++
	}
	return logits, len(ids), nil
}

func (e *script) save() (*mark, error)  { return &mark{pos: e.pos, recent: []int{e.at}}, nil }
func (e *script) restore(k *mark) error { e.pos, e.at = k.pos, k.recent[0]; return nil }
func (e *script) reset() error          { e.pos = 0; return nil }
func (e *script) show(p pictures) {
	if p != nil {
		e.shown = p
	}
}
func (e *script) place(int, []int32) {}

type lines struct {
	mu sync.Mutex
	b  strings.Builder
}

func (l *lines) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *lines) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

// testServer has a conversation for an engine that says something, and for each of more.
func testServer(t *testing.T, says string, more ...engine) (*httptest.Server, *script, *server, *lines) {
	t.Helper()
	return serverOf(t, mustTokenizer(t, filepath.Join("testdata", "text")), qwenFormat, says, more...)
}

func serverOf(t *testing.T, k *tokenizer, f func(*tokenizer) format, says string, more ...engine) (*httptest.Server, *script, *server, *lines) {
	t.Helper()
	e := &script{vocab: 1 + slices.Max(slices.Collect(maps.Keys(k.names))), says: k.markup(nil, says)}
	out := &lines{}
	all, err := newTalks(append([]engine{e}, more...), 2000, 2000)
	if err != nil {
		t.Fatal(err)
	}
	s := newServer("test/model", "secret", k, all, out)
	s.format = f(k)
	h := httptest.NewServer(s.handler())
	t.Cleanup(h.Close)
	return h, e, s, out
}

func post(t *testing.T, h *httptest.Server, body string) (int, string) {
	t.Helper()
	r, _ := http.NewRequest("POST", h.URL+"/v1/chat/completions", strings.NewReader(body))
	r.Header.Set("Authorization", "Bearer secret")
	resp, err := http.DefaultClient.Do(r)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, string(b)
}

type completion struct {
	ID, Object, Model string
	Choices           []struct {
		Message, Delta struct {
			Role, Content string
			Reasoning     string `json:"reasoning_content"`
			Calls         []struct {
				Index    int
				ID, Type string
				Function struct{ Name, Arguments string }
			} `json:"tool_calls"`
		}
		Finish *string `json:"finish_reason"`
	}
	Usage *struct {
		Prompt     int `json:"prompt_tokens"`
		Completion int `json:"completion_tokens"`
		Total      int `json:"total_tokens"`
		Details    struct {
			Cached int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
		Made struct {
			Reasoning int `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	}
}

const hello = `"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello"}]`

// requestLine is what the log's readers let through: a line of any other form is dropped.
var requestLine = regexp.MustCompile(`^request: (POST|GET) /v1/[a-z/]+ model=[A-Za-z0-9._/-]+ status=[0-9]{3}( [a-z_]+=([A-Za-z0-9/._:,<>()-]*|"[A-Za-z0-9 ,._=<>/()-]{0,160}"))*$`)

// chartLine is how the dashboards read a chat's line.
var chartLine = regexp.MustCompile(`model=[^ ]+ status=200 prompt_tokens=[0-9]+ completion_tokens=[0-9]+ ttft=[0-9]+ms total=[0-9]+ms reused=[0-9]+ `)

// spoken is a reply that an engine is told to give, and what the server should make of it.
type spoken struct {
	name, says, ask            string
	reasoning, content, finish string
	calls                      []string
	made, thought              int
}

func TestServe(t *testing.T) {
	const call = "<tool_call>\n<function=look>\n<parameter=at>\n7\n</parameter>\n</function>\n</tool_call>"
	testReplies(t, func(t *testing.T, says string) (*httptest.Server, *lines) {
		h, _, _, out := testServer(t, says)
		return h, out
	}, []spoken{
		{name: "plain", says: "hm</think>Hi 🙂<|im_end|>", reasoning: "hm", content: "Hi 🙂", finish: "stop"},
		{name: "no thinking", says: "Hi<|im_end|>", ask: `,"chat_template_kwargs":{"enable_thinking":false}`, content: "Hi", finish: "stop"},
		{name: "a call", says: "x</think>See:" + call + call + "<|im_end|>", reasoning: "x", content: "See:", finish: "tool_calls",
			calls: []string{`look {"at": 7}`, `look {"at": 7}`}},
		{name: "a stop", says: "</think>one two three<|im_end|>", ask: `,"stop":["zzz"," two t"]`, content: "one", finish: "stop"},
		{name: "half a stop", says: "</think>one two<|im_end|>", ask: `,"stop":" two t"`, content: "one two", finish: "stop"},
		{name: "a stop in thought", says: "one</think>two<|im_end|>", ask: `,"stop":"one"`, reasoning: "one", content: "two", finish: "stop"},
		{name: "cut off", says: "</think>aaaaaaaaaaaaa", ask: `,"max_tokens":1`, finish: "length", made: 1},
		{name: "a budget", says: strings.Repeat("!", 40), ask: `,"thinking_token_budget":3,"max_tokens":8`, finish: "length", made: 8, thought: 3},
		{name: "a budget of nothing", says: "?" + strings.Repeat("!", 9), ask: `,"thinking_token_budget":0,"max_tokens":3`, finish: "length", made: 3},
		{name: "room to answer", says: strings.Repeat("? ", 40), ask: `,"max_tokens":8`, finish: "length", made: 8, thought: 6},
		{name: "a grammar", says: "0<|im_end|>", ask: `,"temperature":0,"chat_template_kwargs":{"enable_thinking":false},"grammar":"root ::= [0-9] \"!\""`,
			content: "0!", finish: "stop", made: 2},
		{name: "a grammar after thought", says: "hm<|im_end|></think>0<|im_end|>", ask: `,"temperature":0,"max_tokens":40,"thinking_token_budget":4,"grammar":"root ::= [0-9] \"!\"?"`,
			reasoning: "hm!", content: "0", finish: "stop"},
		{name: "a grammar and a limit", says: "7", ask: `,"temperature":0,"max_tokens":2,"chat_template_kwargs":{"enable_thinking":false},"grammar":"root ::= [0-9] \"!\"{9}"`,
			content: "7!", finish: "length", made: 2},
	})
}

// TestServeMuse is the same with Muse Glimmer's format, whose replies are messages, each with a head.
func TestServeMuse(t *testing.T) {
	const next = "<|eom|><|start|>assistant"
	const call = ` to=look<|message|><atem:function_calls>
<atem:invoke name="look">
<atem:parameter name="at">7</atem:parameter>
</atem:invoke>
</atem:function_calls>`
	const off = `,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}`
	testReplies(t, func(t *testing.T, says string) (*httptest.Server, *lines) {
		h, _, _, out := serverOf(t, mustMuseTokenizer(t, museText), museFormat, says)
		return h, out
	}, []spoken{
		{name: "plain", says: " to=self<|message|>hm" + next + " to=user<|message|>Hi 🙂<|eot|>", reasoning: "hm", content: "Hi 🙂", finish: "stop"},
		{name: "calls", says: " to=commentary<|message|>See:" + next + call + next + call + "<|eot|>", ask: `,"tools":[{"type":"function","function":{"name":"look"}}]`, content: "See:", finish: "tool_calls",
			calls: []string{`look {"at": 7}`, `look {"at": 7}`}},
		{name: "a stop", says: " to=self<|message|>one two" + next + " to=user<|message|>one two three<|eot|>", ask: `,"stop":" two t"`, reasoning: "one two", content: "one", finish: "stop"},
		// What it says goes on where the server ended the thought: with the message to the user.
		{name: "a budget", says: " to=self<|message|>!!!!!!!!!!!!!!!!!!!!!!!!", ask: `,"temperature":0,"thinking_token_budget":3,"max_tokens":12`, finish: "length", made: 12, thought: 3},
		{name: "no thinking", says: " to=user<|message|>Hi<|eot|>", ask: off, content: "Hi", finish: "stop"},
		{name: "a grammar", says: " to=user<|message|>0<|eot|>", ask: off + `,"grammar":"root ::= [0-9] \"!\""`, content: "0!", finish: "stop"},
		{name: "a grammar after thought", says: " to=self<|message|>hm" + next + " to=user<|message|>0<|eot|>", ask: `,"temperature":0,"grammar":"root ::= [0-9] \"!\"?"`,
			reasoning: "hm", content: "0", finish: "stop"},
		{name: "a grammar and an end in thought", says: " to=self<|message|>hm<|eot|>" + next + " to=user<|message|>0<|eot|>",
			ask: `,"temperature":0,"grammar":"root ::= [0-9] \"!\"?"`, reasoning: "hm\ufffd", content: "0", finish: "stop"}, // the first token instead: half a character
	})
	_, _, s, _ := serverOf(t, mustMuseTokenizer(t, museText), museFormat, "")
	// It can't do without any thought, so whoever wants none gets a little.
	s.effort = "medium"
	for ask, want := range map[string]struct {
		think  int
		effort string
	}{
		`,"max_tokens":1200`: {900, "medium"}, `,"max_tokens":1200,"reasoning_effort":"low"`: {900, "low"},
		`,"max_tokens":1200,"chat_template_kwargs":{"reasoning_effort":"high"}`: {900, "high"},
		`,"max_tokens":1200,"reasoning_effort":"off"`:                           {256, "off"}, `,"max_tokens":1200,"enable_thinking":false`: {256, ""},
		`,"max_tokens":40,"enable_thinking":false`: {10, ""}, `,"max_tokens":1200,"enable_thinking":false,"thinking_token_budget":0`: {0, ""},
	} {
		q, err := s.prepare(strings.NewReader("{" + hello + ask + "}"))
		if err != nil || q.think != want.think || q.Effort != want.effort || q.sampler.topK != 64 {
			t.Errorf("%s: %+v, %v", ask, q, err)
		}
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

// testReplies asks for each reply, whole and as a stream.
func testReplies(t *testing.T, server func(t *testing.T, says string) (*httptest.Server, *lines), all []spoken) {
	for _, x := range all {
		t.Run(x.name, func(t *testing.T) {
			h, out := server(t, x.says)
			status, body := post(t, h, "{"+hello+x.ask+"}")
			var c completion
			if err := json.Unmarshal([]byte(body), &c); err != nil || status != 200 || len(c.Choices) != 1 || c.Usage == nil {
				t.Fatalf("status %d: %s", status, body)
			}
			m := c.Choices[0].Message
			var calls []string
			ids := map[string]bool{}
			for _, k := range m.Calls {
				calls = append(calls, k.Function.Name+" "+k.Function.Arguments)
				ids[k.ID] = true
			}
			check := func(how, reasoning, content, finish string, calls []string) {
				t.Helper()
				if x.reasoning != "" && reasoning != x.reasoning || x.content != "" && content != x.content || finish != x.finish || !slices.Equal(calls, x.calls) {
					t.Errorf("%s: reasoning %q, content %q, finish %q, calls %q", how, reasoning, content, finish, calls)
				}
			}
			check("whole", m.Reasoning, m.Content, *c.Choices[0].Finish, calls)
			if len(ids) != len(m.Calls) {
				t.Error("two calls have one id")
			}
			u := c.Usage
			if x.made != 0 && u.Completion != x.made || x.thought != 0 && u.Made.Reasoning != x.thought || u.Total != u.Prompt+u.Completion || u.Details.Cached != 0 {
				t.Errorf("usage %+v", *u)
			}

			// The same as a stream, which reads nothing of the prompt again.
			status, body = post(t, h, "{"+hello+x.ask+`,"stream":true,"stream_options":{"include_usage":true}}`)
			if status != 200 || !strings.HasSuffix(body, "data: [DONE]\n\n") {
				t.Fatalf("status %d: %s", status, body)
			}
			var reasoning, content, finish string
			calls = nil
			in := bufio.NewScanner(strings.NewReader(strings.TrimSuffix(body, "data: [DONE]\n\n")))
			var usage *completion
			for in.Scan() {
				if in.Text() == "" {
					continue
				}
				var c completion
				if err := json.Unmarshal([]byte(strings.TrimPrefix(in.Text(), "data: ")), &c); err != nil {
					t.Fatalf("%q: %v", in.Text(), err)
				}
				if c.Usage != nil {
					usage = &c
					continue
				}
				d := c.Choices[0].Delta
				reasoning, content = reasoning+d.Reasoning, content+d.Content
				for _, k := range d.Calls {
					if k.Index != len(calls) || k.ID == "" {
						t.Errorf("call %+v", k)
					}
					calls = append(calls, k.Function.Name+" "+k.Function.Arguments)
				}
				if c.Choices[0].Finish != nil {
					finish = *c.Choices[0].Finish
				}
			}
			check("stream", reasoning, content, finish, calls)
			if usage == nil || usage.Usage.Completion != u.Completion || len(usage.Choices) != 0 {
				t.Errorf("the stream's usage: %+v", usage)
			}
			if usage != nil && (usage.Usage.Details.Cached != u.Prompt) {
				t.Errorf("the second request reused %d of %d", usage.Usage.Details.Cached, u.Prompt)
			}
			for _, line := range strings.Split(strings.TrimSpace(out.String()), "\n") {
				if !requestLine.MatchString(line) || !chartLine.MatchString(line) {
					t.Errorf("log line %q", line)
				}
			}
		})
	}
}

func TestOtherNames(t *testing.T) {
	h, _, s, _ := testServer(t, "</think>x<|im_end|>")
	s.also = []string{"old", "older"}
	for name, want := range map[string]int{"test/model": 200, "old": 200, "older": 200, "oldest": 404} {
		status, body := post(t, h, `{"model":"`+name+`",`+hello+`}`)
		if status != want || status == 200 && !strings.Contains(body, `"model":"test/model"`) {
			t.Errorf("%s: status %d: %s", name, status, body)
		}
	}
	r, _ := http.NewRequest("GET", h.URL+"/v1/models", nil)
	r.Header.Set("Authorization", "Bearer secret")
	resp, err := http.DefaultClient.Do(r)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var list struct {
		Data []struct {
			ID    string
			Alias string `json:"alias_of"`
		}
	}
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatal(err)
	}
	if got, want := fmt.Sprint(list.Data), "[{test/model } {old test/model} {older test/model}]"; got != want {
		t.Errorf("listed %s, want %s", got, want)
	}
}

func TestServeRefuses(t *testing.T) {
	h, _, _, out := testServer(t, "</think>x<|im_end|>")
	for name, x := range map[string]struct {
		status int
		body   string
	}{
		"not JSON":          {400, `{`},
		"no messages":       {400, `{}`},
		"model":             {404, `{"model":"other",` + hello + `}`},
		"grammar":           {400, `{` + hello + `,"grammar":"root ::= \"a"}`},
		"grammar type":      {400, `{` + hello + `,"grammar":{}}`},
		"grammar and tools": {400, `{` + hello + `,"grammar":"root ::= \"a\"","tools":[{"type":"function","function":{"name":"f"}}]}`},
		"format":            {400, `{` + hello + `,"response_format":{"type":"json_object"}}`},
		"choice":            {400, `{` + hello + `,"tool_choice":"required"}`},
		"n":                 {400, `{` + hello + `,"n":2}`},
		"temperature":       {400, `{` + hello + `,"temperature":-1}`},
		"max_tokens":        {400, `{` + hello + `,"max_tokens":0}`},
		"budget":            {400, `{` + hello + `,"thinking_token_budget":-1}`},
		"stop":              {400, `{` + hello + `,"stop":[""]}`},
		"penalty":           {400, `{` + hello + `,"presence_penalty":0.5}`},
		"too long":          {400, `{"messages":[{"role":"user","content":"` + strings.Repeat("a b ", 2000) + `"}]}`},
		"all the same":      {200, `{"model":"test/model",` + hello + `,"grammar":"","n":1,"tool_choice":"auto","response_format":{"type":"text"},"stop":null,"logprobs":false}`},
	} {
		status, body := post(t, h, x.body)
		var e struct{ Error struct{ Message string } }
		if json.Unmarshal([]byte(body), &e); status != x.status || (status != 200) != (e.Error.Message != "") {
			t.Errorf("%s: status %d: %s", name, status, body)
		}
	}
	if strings.Contains(out.String(), "a b") {
		t.Error("the log has what was said")
	}
	for _, path := range []string{"/health", "/v1/models"} {
		for key, want := range map[string]int{"": 401, "Bearer wrong": 401, "Bearer secret": 200} {
			r, _ := http.NewRequest("GET", h.URL+path, nil)
			r.Header.Set("Authorization", key)
			resp, err := http.DefaultClient.Do(r)
			if err != nil {
				t.Fatal(err)
			}
			resp.Body.Close()
			if resp.StatusCode != want {
				t.Errorf("%s with key %q: %d", path, key, resp.StatusCode)
			}
		}
	}
}

func TestServePictures(t *testing.T) {
	h, e, s, out := testServer(t, "</think>x<|im_end|>")
	ask := func(url string) (int, string) {
		return post(t, h, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"`+url+`"}},{"type":"text","text":"what is it?"}]}]}`)
	}
	m := image.NewGray(image.Rect(0, 0, 640, 320))
	if status, body := ask(dataURL(t, m)); status != 400 || !strings.Contains(body, "no pictures") {
		t.Errorf("without a tower: status %d: %s", status, body)
	}
	s.eyes = qwenEyes(1 << 18)
	if status, body := ask(dataURL(t, m)); status != 200 || !strings.Contains(body, `"prompt_tokens":`+strconv.Itoa(len(e.promptIDs(t, s))+200)) {
		t.Errorf("status %d: %s", status, body)
	}
	if len(e.shown) != 1 {
		t.Errorf("the engine was shown %d pictures, want 1", len(e.shown))
	}
	if status, body := ask("https://example.com/a.png"); status != 400 || !strings.Contains(body, "data: URL") {
		t.Errorf("a picture elsewhere: status %d: %s", status, body)
	}
	if strings.Contains(out.String(), "base64") {
		t.Error("the log has a picture")
	}
}

// promptIDs gives the same prompt with nothing between the picture's marks.
func (e *script) promptIDs(t *testing.T, s *server) []int {
	t.Helper()
	c := &chat{Messages: []message{{Role: "user", Content: json.RawMessage(`"what is it?"`)}}}
	ids, _, err := s.t.prompt(c)
	if err != nil {
		t.Fatal(err)
	}
	return append(ids, s.t.special[seeOpen], s.t.special[seeClose])
}

// TestServeTurns has one caller leave while it holds the engine and one while it waits, and expects the next to be served.
func TestServeTurns(t *testing.T) {
	h, e, s, out := testServer(t, "</think>"+strings.Repeat("x ", 500))
	e.pause = make(chan struct{})
	start := func() (cancel func(), done chan struct{}) {
		ctx, stop := context.WithCancel(t.Context())
		done = make(chan struct{})
		r, _ := http.NewRequestWithContext(ctx, "POST", h.URL+"/v1/chat/completions", strings.NewReader("{"+hello+"}"))
		r.Header.Set("Authorization", "Bearer secret")
		go func() {
			defer close(done)
			if resp, err := http.DefaultClient.Do(r); err == nil {
				resp.Body.Close()
			}
		}()
		return stop, done
	}
	leave, left := start()
	e.pause <- struct{}{} // the first one is making its reply
	leave2, left2 := start()
	time.Sleep(50 * time.Millisecond)
	leave2()
	<-left2
	leave()
	<-left
	close(e.pause)
	status, body := post(t, h, "{"+hello+`,"max_tokens":4}`)
	if status != 200 {
		t.Errorf("status %d: %s", status, body)
	}
	for range 100 {
		if strings.Count(out.String(), "status=499") == 2 {
			select {
			case err := <-s.failed:
				t.Errorf("a caller that left passed for a failure of the engine: %v", err)
			default:
			}
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Errorf("the log: %s", out.String())
}

// TestServeTogether has a reply wait half way while another conversation gets its own.
func TestServeTogether(t *testing.T) {
	e2 := &script{}
	h, e, _, _ := testServer(t, "</think>one two<|im_end|>", e2)
	e2.vocab, e2.says = e.vocab, e.says
	e.pause = make(chan struct{})
	first := make(chan string)
	go func() {
		_, body := post(t, h, "{"+hello+"}")
		first <- body
	}()
	e.pause <- struct{}{} // it has begun
	for range 2 {
		if status, body := post(t, h, "{"+hello+"}"); status != 200 || !strings.Contains(body, "one two") {
			t.Errorf("status %d: %s", status, body)
		}
	}
	close(e.pause)
	if body := <-first; !strings.Contains(body, "one two") {
		t.Error(body)
	}
}

func TestServeFailure(t *testing.T) {
	h, e, s, out := testServer(t, "</think>x<|im_end|>")
	e.err = errors.New("the card's private words")
	status, body := post(t, h, "{"+hello+"}")
	if status != 500 || strings.Contains(body, "private") {
		t.Errorf("status %d: %s", status, body)
	}
	select {
	case <-s.failed:
	default:
		t.Error("the server doesn't know")
	}
	if status, body = post(t, h, "{"+hello+`,"stream":true}`); status != 200 || !strings.Contains(body, `"error"`) || strings.Contains(body, "[DONE]") {
		t.Errorf("stream: status %d: %s", status, body)
	}
	if !strings.Contains(out.String(), "status=500") {
		t.Errorf("the log: %s", out.String())
	}
}

// TestSampler compares how often tokens are drawn with their shares.
func TestSampler(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 1))
	logits := make([]float32, 3000)
	for i := range logits {
		logits[i] = float32(r.NormFloat64()) - 8
	}
	for i, x := range []float32{2, 1.5, 1.5, 1, 0} {
		logits[700*i+3] = x
	}
	for _, x := range []struct {
		s    sampler
		want []int // the tokens that can be drawn
	}{
		{sampler{temperature: 0}, []int{3}},
		{sampler{temperature: 1, topK: 1, topP: 1}, []int{3}},
		{sampler{temperature: 1, topK: 3, topP: 1}, []int{3, 703, 1403}},
		{sampler{temperature: 0.7, topK: 20, topP: 0.5}, []int{3, 703}},
		{sampler{temperature: 1, topK: 20, topP: 0}, []int{3}},
		{sampler{temperature: 1, topK: 0, topP: 1, minP: 0.3}, []int{3, 703, 1403, 2103}},
		{sampler{temperature: 2, topK: 1000, topP: 1, minP: 0.3}, []int{3, 703, 1403, 2103, 2803}},
	} {
		s := x.s
		s.random = r
		const n = 4000
		drawn := map[int]int{}
		for range n {
			drawn[s.pick(logits, nil)]++
		}
		sum := 0.0
		for _, id := range x.want {
			sum += math.Exp(float64(logits[id]) / max(s.temperature, 1e-9) * float64(min(1, len(x.want)-1)))
		}
		name := fmt.Sprintf("temperature %v, top %d, %v, %v", s.temperature, s.topK, s.topP, s.minP)
		if len(drawn) != len(x.want) {
			t.Errorf("%s: drew %v", name, drawn)
			continue
		}
		if len(x.want) > 1 {
			for _, id := range x.want {
				share := math.Exp(float64(logits[id])/s.temperature) / sum
				if got := float64(drawn[id]) / n; math.Abs(got-share) > 0.035 {
					t.Errorf("%s: drew %d %.3f of the time, want %.3f", name, id, got, share)
				}
			}
		}
	}
}
