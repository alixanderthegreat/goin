package main

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	mrand "math/rand/v2"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"time"
)

const maxBody = 64 << 20

// server answers OpenAI's chat API for one model, some requests at a time, its APIs for transcriptions and embeddings for two
// others, and goinfer's for reranking for a fourth. It may have only some of them.
type server struct {
	speech   *speech
	embed    *embedder
	reranker *reranker
	name     string
	origins  map[string]origin // of each model, by its name
	key      string            // a caller must send it; "" for none
	t        *tokenizer
	talks    *talks
	pixels   int        // the most in a picture, or 0 if it takes none
	failed   chan error // the engine's first error: what it holds after that can't be trusted
	log      *log.Logger
}

func newServer(name, key string, t *tokenizer, k *talks, out io.Writer) *server {
	return &server{name: name, key: key, t: t, talks: k, origins: map[string]origin{}, failed: make(chan error, 1), log: log.New(out, "", 0)}
}

// origin is where a model came from and where it is.
type origin struct {
	dir   string
	cards []int // as this process counts them
}

// listed is a model as /v1/models has it: OpenAI's fields, and goin's own for whoever wants to know what is loaded.
func (s *server) listed(name string) map[string]any {
	m := map[string]any{"id": name, "object": "model", "owned_by": "goin"}
	if p, ok := s.origins[name]; ok {
		m["path"], m["cards"] = p.dir, p.cards
	}
	return m
}

// small gives the names of the models beside the chat's.
func (s *server) small() (names []string) {
	if s.speech != nil {
		names = append(names, s.speech.name)
	}
	if s.embed != nil {
		names = append(names, s.embed.name)
	}
	if s.reranker != nil {
		names = append(names, s.reranker.name)
	}
	return names
}

func (s *server) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) {
		list := []any{}
		if s.talks != nil {
			chat := s.listed(s.name)
			chat["context_length"] = s.talks.size
			list = append(list, chat)
		}
		for _, name := range s.small() {
			list = append(list, s.listed(name))
		}
		writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": list, "build": build()})
	})
	if s.talks != nil {
		mux.HandleFunc("POST /v1/chat/completions", s.complete)
	}
	if s.speech != nil {
		mux.HandleFunc("POST /v1/audio/transcriptions", s.transcribe)
	}
	if s.embed != nil {
		mux.HandleFunc("POST /v1/embeddings", s.embeddings)
	}
	if s.reranker != nil {
		mux.HandleFunc("POST /v1/systemone", s.rerank)
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if s.key != "" && subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+s.key)) != 1 {
			writeError(w, &apiError{http.StatusUnauthorized, "the API key is missing or wrong"})
			return
		}
		mux.ServeHTTP(w, r)
	})
}

// apiError is an error the caller is told.
type apiError struct {
	status int
	text   string
}

func (e *apiError) Error() string { return e.text }

func badRequest(format string, args ...any) error {
	return &apiError{http.StatusBadRequest, fmt.Sprintf(format, args...)}
}

func errorBody(e *apiError) any {
	kind := "invalid_request_error"
	if e.status >= 500 {
		kind = "server_error"
	}
	return map[string]any{"error": map[string]any{"message": e.text, "type": kind, "code": e.status}}
}

func writeError(w http.ResponseWriter, e *apiError) { writeJSON(w, e.status, errorBody(e)) }

func writeJSON(w http.ResponseWriter, status int, x any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	e := json.NewEncoder(w)
	e.SetEscapeHTML(false)
	e.Encode(x) // a failure means the caller is gone
}

// request is the body of a chat completion.
type request struct {
	chat
	Model         string `json:"model"`
	Stream        bool   `json:"stream"`
	StreamOptions struct {
		Usage bool `json:"include_usage"`
	} `json:"stream_options"`
	MaxTokens      *int            `json:"max_tokens"`
	MaxTokens2     *int            `json:"max_completion_tokens"`
	ThinkingBudget *int            `json:"thinking_token_budget"`
	Temperature    *float64        `json:"temperature"`
	TopK           *int            `json:"top_k"`
	TopP           *float64        `json:"top_p"`
	MinP           *float64        `json:"min_p"`
	Seed           *uint64         `json:"seed"`
	Stop           json.RawMessage `json:"stop"`
	Grammar        string          `json:"grammar"` // what the answer has to follow, in GBNF
	Template       struct {
		Thinking *bool  `json:"enable_thinking"`
		Effort   string `json:"reasoning_effort"`
	} `json:"chat_template_kwargs"`

	// What this server doesn't do. It says so, as an answer that ignored them could pass for a right one.
	N              *int `json:"n"`
	ResponseFormat *struct {
		Type string `json:"type"`
	} `json:"response_format"`
	ToolChoice json.RawMessage    `json:"tool_choice"`
	Logprobs   bool               `json:"logprobs"`
	LogitBias  map[string]float64 `json:"logit_bias"`
	Frequency  float64            `json:"frequency_penalty"`
	Presence   float64            `json:"presence_penalty"`
}

// order is a request ready to run.
type order struct {
	request
	ids     []int
	system  int
	most    int // tokens to make
	think   int // of which reasoning
	stops   []string
	sampler sampler
	grammar *grammar
}

func (s *server) prepare(body io.Reader) (*order, error) {
	q := &order{}
	if err := json.NewDecoder(body).Decode(&q.request); err != nil {
		var large *http.MaxBytesError
		if errors.As(err, &large) {
			return nil, &apiError{http.StatusRequestEntityTooLarge, "the request is too large"}
		}
		return nil, badRequest("the request isn't a chat completion's JSON: %v", err)
	}
	if q.Model != "" && q.Model != s.name {
		return nil, &apiError{http.StatusNotFound, fmt.Sprintf("no model %q here, only %q", q.Model, s.name)}
	}
	given := func(raw json.RawMessage) bool { return raw != nil && string(raw) != "null" && string(raw) != `""` }
	choice := string(q.ToolChoice)
	switch {
	case q.N != nil && *q.N != 1:
		return nil, badRequest("n: only one choice is supported")
	case q.ResponseFormat != nil && q.ResponseFormat.Type != "" && q.ResponseFormat.Type != "text":
		return nil, badRequest("response_format %q isn't supported", q.ResponseFormat.Type)
	case given(q.ToolChoice) && choice != `"auto"` && choice != `"none"`:
		return nil, badRequest("tool_choice %s isn't supported", choice)
	case q.Logprobs:
		return nil, badRequest("logprobs aren't supported")
	case len(q.LogitBias) > 0:
		return nil, badRequest("logit_bias isn't supported")
	case q.Frequency != 0 || q.Presence != 0:
		return nil, badRequest("penalties aren't supported")
	}
	if choice == `"none"` {
		q.Tools = nil
	}
	if q.Grammar != "" {
		if len(q.Tools) > 0 {
			return nil, badRequest("a grammar and tools aren't supported together")
		}
		var err error
		if q.grammar, err = parseGrammar(q.Grammar); err != nil {
			return nil, badRequest("grammar: %v", err)
		}
	}
	if q.Thinking == nil {
		q.Thinking = q.Template.Thinking
	}
	if q.Effort == "" {
		q.Effort = q.Template.Effort
	}
	if given(q.Stop) {
		var one string
		if json.Unmarshal(q.Stop, &one) == nil {
			q.stops = []string{one}
		} else if json.Unmarshal(q.Stop, &q.stops) != nil {
			return nil, badRequest("stop isn't a string or a list of them")
		}
		for _, x := range q.stops {
			if x == "" {
				return nil, badRequest("a stop is empty")
			}
		}
	}

	// What a request leaves out is as the checkpoint's generation_config.json has it.
	q.sampler = sampler{temperature: 1, topK: 20, topP: 0.95}
	seed := mrand.Uint64()
	for _, x := range []struct {
		name     string
		from     *float64
		to       *float64
		low, top float64
	}{
		{"temperature", q.Temperature, &q.sampler.temperature, 0, 100}, {"top_p", q.TopP, &q.sampler.topP, 0, 1}, {"min_p", q.MinP, &q.sampler.minP, 0, 1},
	} {
		if x.from != nil {
			if *x.to = *x.from; !(*x.from >= x.low && *x.from <= x.top) {
				return nil, badRequest("%s %v is out of range", x.name, *x.from)
			}
		}
	}
	if q.TopK != nil {
		q.sampler.topK = *q.TopK
	}
	if q.Seed != nil {
		seed = *q.Seed
	}
	q.sampler.random = mrand.New(mrand.NewPCG(seed, 0))

	var err error
	q.pixels = s.pixels
	if q.ids, q.system, err = s.t.prompt(&q.chat); err != nil {
		return nil, badRequest("%v", err)
	}
	if len(q.ids) >= s.talks.size {
		return nil, badRequest("the prompt has %d tokens, and the context holds %d", len(q.ids), s.talks.size)
	}
	q.most = s.talks.size - len(q.ids)
	if q.MaxTokens == nil {
		q.MaxTokens = q.MaxTokens2
	}
	if n := q.MaxTokens; n != nil {
		if *n < 1 {
			return nil, badRequest("max_tokens %d is out of range", *n)
		}
		q.most = min(q.most, *n)
	}
	q.think = q.most - q.most/4 // so that there's room for an answer
	if n := q.ThinkingBudget; n != nil {
		if *n < 0 {
			return nil, badRequest("thinking_token_budget %d is out of range", *n)
		}
		q.think = min(q.think, *n)
	}
	return q, nil
}

// answer is what a chat completion came to.
type answer struct {
	id                       string
	created                  int64
	reasoning, content       strings.Builder
	calls                    []*toolCall
	finish                   string
	made, thought, reused    int
	guessed, right           int       // tokens
	begin, started, answered time.Time // the request, its turn, its first token
}

func (a *answer) usage(prompt int) any {
	return map[string]any{"prompt_tokens": prompt, "completion_tokens": a.made, "total_tokens": prompt + a.made,
		"prompt_tokens_details":     map[string]int{"cached_tokens": a.reused},
		"completion_tokens_details": map[string]int{"reasoning_tokens": a.thought}}
}

const clientGone = 499 // the status logged when the caller left

func (s *server) complete(w http.ResponseWriter, r *http.Request) {
	a := &answer{begin: time.Now(), id: "chatcmpl-" + strings.ToLower(rand.Text()), created: time.Now().Unix()}
	q, err := s.prepare(http.MaxBytesReader(w, r.Body, maxBody))
	var out *stream
	if err == nil {
		if q.Stream {
			out = &stream{w: w, s: s, a: a}
		}
		err = s.run(r.Context(), q, a, out)
	}
	status := http.StatusOK
	if err != nil {
		known := s.known(r.Context(), err)
		status = known.status
		if out != nil && out.begun {
			out.send(errorBody(known))
		} else {
			writeError(w, known)
		}
	} else if out != nil {
		out.end(a.finish, q.StreamOptions.Usage, a.usage(len(q.ids)))
	} else {
		m := map[string]any{"role": "assistant", "content": a.content.String()}
		if a.reasoning.Len() > 0 {
			m["reasoning_content"] = a.reasoning.String()
		}
		if len(a.calls) > 0 {
			m["tool_calls"] = a.calls
		}
		writeJSON(w, http.StatusOK, map[string]any{"id": a.id, "object": "chat.completion", "created": a.created, "model": s.name,
			"choices": []any{map[string]any{"index": 0, "message": m, "finish_reason": a.finish}}, "usage": a.usage(len(q.ids))})
	}
	s.logRequest(status, q, a)
}

// logRequest writes a line of counts and times, never what was said.
func (s *server) logRequest(status int, q *order, a *answer) {
	line := fmt.Sprintf("request: POST /v1/chat/completions model=%s status=%d", s.name, status)
	if q != nil {
		since := func(from, to time.Time) string {
			if from.IsZero() || to.IsZero() {
				return "-"
			}
			return fmt.Sprintf("%dms", to.Sub(from).Milliseconds())
		}
		finish := a.finish
		if finish == "" {
			finish = "-"
		}
		line += fmt.Sprintf(" prompt_tokens=%d completion_tokens=%d ttft=%s total=%s reused=%d queued=%s thought=%d finish=%s id=%s guessed=%d right=%d", len(q.ids), a.made,
			since(a.begin, a.answered), since(a.begin, time.Now()), a.reused, since(a.begin, a.started), a.thought, finish, a.id, a.guessed, a.right)
	}
	s.log.Print(line)
}

// run waits for the request's turn and makes its reply. out gets it as it comes, if it isn't nil.
func (s *server) run(ctx context.Context, q *order, a *answer, out *stream) error {
	k, err := s.talks.take(ctx, q.ids)
	if err != nil {
		return err
	}
	defer s.talks.give(k)
	a.started = time.Now()
	if out != nil {
		out.begin()
	}
	k.show(q.pictures)
	defer k.show(nil)
	// A later request parts from this one after the system's part, or where the reply starts: its reasoning isn't
	// sent back by every client.
	logits, reused, err := k.read(ctx, q.ids, q.system, len(q.ids))
	if err != nil {
		return err
	}
	a.reused = reused
	defer func() { a.guessed, a.right = k.tried, k.right }()
	r := s.t.newReply(&q.chat)
	r.callID = "call_" + strings.TrimPrefix(a.id, "chatcmpl-")[:12] + "_"
	cut := stopper{stops: q.stops}
	say := func(d delta, last bool) {
		d.content = cut.add(d.content)
		if last || d.call != nil {
			d.content += cut.flush()
		}
		if d.call != nil {
			a.calls = append(a.calls, d.call)
		}
		a.reasoning.WriteString(d.reasoning)
		a.content.WriteString(d.content)
		if out != nil {
			out.say(d, len(a.calls)-1)
		}
	}
	// A grammar is for the answer. The reasoning before it is free, but can't be the end.
	var held *constraint
	var allow func(id int) bool
	if q.grammar != nil {
		held = s.t.constrain(q.grammar)
		allow = func(id int) bool {
			if r.thinking {
				return !s.t.ending(id)
			}
			return held.allows(id)
		}
	}
	for {
		id := q.sampler.pick(logits, allow)
		if held != nil && held.m.err != nil {
			return badRequest("grammar: %v", held.m.err)
		}
		if id < 0 {
			return errors.New("no token can be picked")
		}
		if r.thinking && a.thought >= q.think {
			id = s.t.special[thinkClose]
		}
		if a.made++; a.made == 1 {
			a.answered = time.Now()
		}
		answering := !r.thinking
		d := r.add(id)
		say(d, r.done)
		if r.thinking {
			a.thought++
		}
		if held != nil && answering {
			held.add(id)
		}
		if r.done || cut.hit || held != nil && !r.thinking && held.m.done(held.at) {
			a.finish = "stop"
			break
		}
		if a.made == q.most {
			a.finish = "length"
			break
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if logits, err = k.step(ctx, id); errors.Is(err, errFull) {
			a.finish = "length"
			break
		} else if err != nil {
			return err
		}
	}
	if !cut.hit && !r.done {
		say(r.end(), true)
	}
	if a.finish == "stop" && len(a.calls) > 0 {
		a.finish = "tool_calls"
	}
	return nil
}

// stopper ends a text at the first of its stops. It holds back what may be the start of one.
type stopper struct {
	stops []string
	held  string
	hit   bool
}

func (c *stopper) add(s string) string {
	if c.hit {
		return ""
	}
	if len(c.stops) == 0 || s == "" {
		return s
	}
	s = c.held + s
	at := len(s)
	for _, x := range c.stops {
		if i := strings.Index(s, x); i >= 0 && i <= at {
			at, c.hit = i, true
		}
	}
	if c.hit {
		c.held = ""
		return s[:at]
	}
	for _, x := range c.stops {
		for n := min(len(x)-1, len(s)); n > len(s)-at; n-- {
			if strings.HasSuffix(s, x[:n]) {
				at = len(s) - n
				break
			}
		}
	}
	c.held = s[at:]
	return s[:at]
}

func (c *stopper) flush() string {
	s := c.held
	c.held = ""
	return s
}

// stream writes a reply as server-sent events.
type stream struct {
	w     http.ResponseWriter
	s     *server
	a     *answer
	begun bool
}

func (o *stream) begin() {
	o.begun = true
	o.w.Header().Set("Content-Type", "text/event-stream")
	o.w.Header().Set("Cache-Control", "no-cache")
	o.chunk(map[string]any{"role": "assistant", "content": ""}, nil)
}

func (o *stream) say(d delta, call int) {
	m := map[string]any{}
	if d.reasoning != "" {
		m["reasoning_content"] = d.reasoning
	}
	if d.content != "" {
		m["content"] = d.content
	}
	if d.call != nil {
		m["tool_calls"] = []any{map[string]any{"index": call, "id": d.call.ID, "type": d.call.Type, "function": d.call.Function}}
	}
	if len(m) > 0 {
		o.chunk(m, nil)
	}
}

func (o *stream) chunk(delta map[string]any, finish any) {
	o.send(o.body([]any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}))
}

func (o *stream) body(choices []any) map[string]any {
	return map[string]any{"id": o.a.id, "object": "chat.completion.chunk", "created": o.a.created, "model": o.s.name, "choices": choices}
}

func (o *stream) end(finish string, withUsage bool, usage any) {
	o.chunk(map[string]any{}, finish)
	if withUsage {
		b := o.body([]any{})
		b["usage"] = usage
		o.send(b)
	}
	io.WriteString(o.w, "data: [DONE]\n\n")
	http.NewResponseController(o.w).Flush()
}

func (o *stream) send(x any) {
	io.WriteString(o.w, "data: ")
	e := json.NewEncoder(o.w)
	e.SetEscapeHTML(false)
	e.Encode(x) // and a line's end
	io.WriteString(o.w, "\n")
	http.NewResponseController(o.w).Flush()
}

const serveUsage = `usage: goin serve -gpus LAYERS,... [flags] DIR
       goin serve [-whisper DIR] [-embed DIR] [-rerank DIR] [flags]

It answers GET /health, GET /v1/models and POST /v1/chat/completions; with -whisper POST /v1/audio/transcriptions, which
takes 16 kHz WAV files; with -embed POST /v1/embeddings; and with -rerank POST /v1/systemone, for questions of type rerank. With GOIN_API_KEY set, a caller must send that key as a bearer token; without it, only this machine
may be served.

`

var plainName = regexp.MustCompile(`^[A-Za-z0-9._/-]+$`)

// nameOr gives a model's name: the folder's if there is none.
func nameOr(name, dir string) (string, error) {
	if name == "" {
		full, err := filepath.Abs(dir)
		if err != nil {
			return "", err
		}
		name = filepath.Base(full)
	}
	if !plainName.MatchString(name) {
		return "", fmt.Errorf("model name %q: only letters, digits and ._/-", name)
	}
	return name, nil
}

func serve(args []string) error {
	f := flag.NewFlagSet("serve", flag.ExitOnError)
	addr := f.String("addr", "127.0.0.1:11435", "`address` to listen on")
	split := f.String("gpus", "", "how many `layers` go on each card, such as 20,20")
	count := f.Int("talks", 2, "how many conversations to hold, and requests to answer at once")
	pool := f.Int("pool", 0, "`tokens` of room for all conversations together (default half as much again as -size, or the same for one)")
	size := f.Int("size", 131072, "`tokens` a conversation may have")
	batch := f.Int("batch", 1024, "`tokens` of a prompt to read at once")
	draft := f.Int("draft", mostDrafts, "how many `tokens` of a reply to guess at most, and check at once, by copying and with the model's own guesser: the reply is the same without, but slower. 0 is for none")
	pixels := f.Int("pixels", 1<<21, "the most `pixels` in a picture or a video's frame: a larger one is shrunk. A token is 1024 of them. 0 is for no pictures, and leaves 1.2 GB of the first card free")
	name := f.String("model", "", "the model's `name` (default the folder's)")
	ear := f.String("whisper", "", "the `folder` of a Whisper checkpoint, to transcribe speech with")
	earName := f.String("whisper-model", "", "its `name` (default the folder's)")
	earCard := f.Int("whisper-gpu", 0, "the `card` it goes on")
	embed := f.String("embed", "", "the `folder` of an EmbeddingGemma 2 checkpoint, to turn texts into vectors with")
	embedName := f.String("embed-model", "", "its `name` (default the folder's)")
	embedCard := f.Int("embed-gpu", 0, "the `card` it goes on")
	rank := f.String("rerank", "", "the `folder` of a Qwen3-Reranker checkpoint, to tell with how well passages meet a query")
	rankName := f.String("rerank-model", "", "its `name` (default the folder's)")
	rankCard := f.Int("rerank-gpu", 0, "the `card` it goes on")
	f.Usage = func() {
		fmt.Fprint(f.Output(), serveUsage)
		f.PrintDefaults()
	}
	f.Parse(args)
	chats := f.NArg() == 1 && *split != ""
	if !chats && (f.NArg() > 0 || *split != "" || *ear+*embed+*rank == "") {
		f.Usage()
		os.Exit(2)
	}
	dir, key := f.Arg(0), os.Getenv("GOIN_API_KEY")
	os.Unsetenv("GOIN_API_KEY")
	if *size < 1 || *size > math.MaxInt32 || *batch < 2 {
		return errors.New("-size or -batch is out of range")
	}
	if *pool == 0 {
		if *pool = *size; *count > 1 {
			*pool += *size / 2
		}
	}
	if *draft < 0 || *draft > mostDrafts {
		return errors.New("-draft is out of range")
	}
	if *pixels != 0 && (*pixels < 1<<18 || *pixels > mostPixels) {
		return errors.New("-pixels is out of range")
	}
	if *count < 1 || *count > 16 || *pool < *size || *pool > *count**size {
		return errors.New("-talks or -pool is out of range")
	}
	var err error
	if chats {
		if *name, err = nameOr(*name, dir); err != nil {
			return err
		}
	}
	for _, x := range []struct{ name, dir *string }{{earName, ear}, {embedName, embed}, {rankName, rank}} {
		if *x.dir != "" {
			if *x.name, err = nameOr(*x.name, *x.dir); err != nil {
				return err
			}
		}
	}
	l, err := net.Listen("tcp", *addr)
	if err != nil {
		return err
	}
	defer l.Close()
	if a := l.Addr().(*net.TCPAddr); key == "" && !a.IP.IsLoopback() {
		return fmt.Errorf("%v is open to other machines: set GOIN_API_KEY", a)
	}

	began := time.Now()
	s := newServer(*name, key, nil, nil, os.Stderr)
	var names []string
	if chats {
		names = append(names, *name)
		g, err := s.loadChat(dir, *split, *size, *pool, *batch, *count, *pixels, *draft)
		if g != nil {
			defer g.close()
		}
		if err != nil {
			return err
		}
		cards, _, err := parseSplit(*split)
		if err != nil {
			return err
		}
		s.origins[*name] = origin{dir, cards}
	}
	if *ear != "" {
		t, w, err := loadTranscriber(*ear, *earCard)
		if err != nil {
			return err
		}
		defer w.close()
		s.speech = newSpeech(*earName, t)
		s.origins[*earName] = origin{*ear, []int{*earCard}}
	}
	if *embed != "" {
		x, e, err := loadEmbedder(*embed, *embedName, *embedCard)
		if err != nil {
			return err
		}
		defer e.close()
		s.embed = x
		s.origins[*embedName] = origin{*embed, []int{*embedCard}}
	}
	if *rank != "" {
		x, e, err := loadReranker(*rank, *rankName, *rankCard)
		if err != nil {
			return err
		}
		defer e.close()
		s.reranker = x
		s.origins[*rankName] = origin{*rank, []int{*rankCard}}
	}
	names = append(names, s.small()...)
	s.log.Printf("goin serving on %v: %s, loaded in %.1f s, build %s", l.Addr(), strings.Join(names, ", "), time.Since(began).Seconds(), build())

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	h := &http.Server{Handler: s.handler(), ReadHeaderTimeout: 10 * time.Second}
	ended := make(chan error, 1)
	go func() { ended <- h.Serve(l) }()
	select {
	case err = <-ended:
	case err = <-s.failed: // whoever started this can start it again, with the cards afresh
		err = fmt.Errorf("the engine failed: %w", err)
	case <-ctx.Done():
	}
	stop, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	if h.Shutdown(stop) != nil {
		h.Close() // ends the requests that are left
		if s.talks != nil {
			for range *count {
				s.talks.turns <- struct{}{}
			}
		}
		if s.speech != nil {
			s.speech.turn <- struct{}{}
		}
		if s.embed != nil {
			s.embed.turn <- struct{}{}
		}
		if s.reranker != nil {
			s.reranker.turn <- struct{}{}
		}
	}
	return err
}

// loadChat puts the chat model on the cards. They are the caller's to close, even after an error.
func (s *server) loadChat(dir, split string, size, pool, batch, count, pixels, draft int) (*gpus, error) {
	cards, layers, err := parseSplit(split)
	if err != nil {
		return nil, err
	}
	if s.t, err = loadTokenizer(dir); err != nil {
		return nil, err
	}
	m, err := load(dir)
	if err != nil {
		return nil, err
	}
	if draft == 0 {
		m.mtp = nil
	}
	g, err := newGPUs(m, cards, layers, size, pool, false)
	if err != nil {
		return nil, err
	}
	if err := g.batches(min(batch, size), true); err != nil {
		return g, err
	}
	if m.vision != nil && pixels > 0 {
		if err := g.see(pixels); err != nil {
			return g, fmt.Errorf("%w (-pixels 0 does without pictures)", err)
		}
		s.pixels = pixels
	}
	g.drafts(draft + 1)
	engines := make([]engine, count)
	for i := range engines {
		if engines[i], err = g.open(); err != nil {
			return g, err
		}
	}
	if s.talks, err = newTalks(engines, size, pool); err != nil {
		return g, err
	}
	for _, k := range s.talks.all {
		k.drafts = min(draft, g.checks-1)
	}
	return g, nil
}
