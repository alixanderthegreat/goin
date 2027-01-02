package main

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	mrand "math/rand/v2"
	"net/http"
	"slices"
	"strings"
	"sync"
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
	also     []string          // other names that a chat may ask for
	origins  map[string]origin // of each model, by its name
	key      string            // a caller must send it; "" for none
	t        *tokenizer
	format   format
	effort   string // the reasoning_effort of a request that names none; "" for the model's own
	talks    *talks
	past     *known     // what they have held
	eyes     eyes       // nil if it takes no pictures
	voice    *voice     // nil if it can't speak
	live     sync.Mutex // held by a live conversation: there is one at a time
	failed   chan error // the engine's first error: what it holds after that can't be trusted
	log      *log.Logger
	closers  []func() error // give the cards back, in the order the models were loaded
}

func newServer(name, key string, t *tokenizer, k *talks, out io.Writer) *server {
	return &server{name: name, key: key, t: t, format: qwenFormat(t), talks: k, past: newKnown(knownMost), origins: map[string]origin{}, failed: make(chan error, 1), log: log.New(out, "", 0)}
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

// smallModel is a model beside the chat's. It answers one kind of request, one at a time.
type smallModel struct {
	name, path string
	answer     http.HandlerFunc
	turn       chan struct{}
}

// small gives the models beside the chat's.
func (s *server) small() (all []smallModel) {
	if x := s.speech; x != nil {
		all = append(all, smallModel{x.name, "/v1/audio/transcriptions", s.transcribe, x.turn})
	}
	if x := s.embed; x != nil {
		all = append(all, smallModel{x.name, "/v1/embeddings", s.embeddings, x.turn})
	}
	if x := s.reranker; x != nil {
		all = append(all, smallModel{x.name, "/v1/systemone", s.rerank, x.turn})
	}
	return all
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
		for _, x := range s.small() {
			list = append(list, s.listed(x.name))
		}
		if s.talks != nil {
			for _, name := range s.also { // for callers that look for the name they were told
				list = append(list, map[string]any{"id": name, "object": "model", "owned_by": "goin", "context_length": s.talks.size, "alias_of": s.name})
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": list, "build": build()})
	})
	if s.talks != nil {
		mux.HandleFunc("POST /v1/chat/completions", s.complete)
		if s.voice != nil && s.voice.live {
			mux.HandleFunc("GET /v1/realtime", s.realtime)
		}
	}
	for _, x := range s.small() {
		mux.HandleFunc("POST "+x.path, x.answer)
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
	Modalities     []string        `json:"modalities"`
	Audio          *spokenAudio    `json:"audio"`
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
	extra   int // that it may make on top, for what isn't the answer: who asked for no reasoning gets all of most for that
	stops   []string
	sampler sampler
	grammar *grammar
}

// prepare reads a request and checks all of it, so that what is wrong with it is told before it waits for its turn.
func (s *server) prepare(body io.Reader) (*order, error) {
	q := &order{}
	if err := json.NewDecoder(body).Decode(&q.request); err != nil {
		if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
			return nil, &apiError{http.StatusRequestEntityTooLarge, "the request is too large"}
		}
		return nil, badRequest("the request isn't a chat completion's JSON: %v", err)
	}
	if q.Model != "" && q.Model != s.name && !slices.Contains(s.also, q.Model) {
		return nil, &apiError{http.StatusNotFound, fmt.Sprintf("no model %q here, only %q", q.Model, s.name)}
	}
	if q.Thinking == nil {
		q.Thinking = q.Template.Thinking
	}
	if q.Effort == "" {
		q.Effort = q.Template.Effort
	}
	if q.Effort == "" && !q.silent() {
		q.Effort = s.effort
	}
	q.sampler = s.format.sampler
	for _, step := range []func() error{q.supported, q.readGrammar, q.readStops, q.readSampler, func() error { return q.readVoice(s.voice) }} {
		if err := step(); err != nil {
			return nil, err
		}
	}
	var err error
	q.eyes = s.eyes
	if q.ids, q.system, err = s.format.prompt(&q.chat); err != nil {
		return nil, badRequest("%v", err)
	}
	if err := q.limit(s.talks.size, s.format.least); err != nil {
		return nil, err
	}
	return q, nil
}

// given tells if a field was sent with something in it.
func given(raw json.RawMessage) bool {
	return raw != nil && string(raw) != "null" && string(raw) != `""`
}

// supported refuses what this server doesn't do.
func (q *order) supported() error {
	choice := string(q.ToolChoice)
	switch {
	case q.N != nil && *q.N != 1:
		return badRequest("n: only one choice is supported")
	case q.ResponseFormat != nil && q.ResponseFormat.Type != "" && q.ResponseFormat.Type != "text":
		return badRequest("response_format %q isn't supported", q.ResponseFormat.Type)
	case given(q.ToolChoice) && choice != `"auto"` && choice != `"none"`:
		return badRequest("tool_choice %s isn't supported", choice)
	case q.Logprobs:
		return badRequest("logprobs aren't supported")
	case len(q.LogitBias) > 0:
		return badRequest("logit_bias isn't supported")
	case q.Frequency != 0 || q.Presence != 0:
		return badRequest("penalties aren't supported")
	}
	if choice == `"none"` {
		q.Tools = nil
	}
	return nil
}

func (q *order) readGrammar() (err error) {
	if q.Grammar == "" {
		return nil
	}
	if len(q.Tools) > 0 {
		return badRequest("a grammar and tools aren't supported together")
	}
	if q.grammar, err = parseGrammar(q.Grammar); err != nil {
		return badRequest("grammar: %v", err)
	}
	return nil
}

func (q *order) readStops() error {
	if !given(q.Stop) {
		return nil
	}
	var one string
	if json.Unmarshal(q.Stop, &one) == nil {
		q.stops = []string{one}
	} else if json.Unmarshal(q.Stop, &q.stops) != nil {
		return badRequest("stop isn't a string or a list of them")
	}
	if slices.Contains(q.stops, "") {
		return badRequest("a stop is empty")
	}
	return nil
}

// readSampler sets how tokens are picked, where the request says something of it.
func (q *order) readSampler() error {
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
				return badRequest("%s %v is out of range", x.name, *x.from)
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
	return nil
}

// mostHeads is room for saying whom a short thought and the answer are for.
const mostHeads = 64

// limit sets how many tokens to make, in a context of size. least is what a model has to think, asked to or not.
func (q *order) limit(size, least int) error {
	if len(q.ids) >= size {
		return badRequest("the prompt has %d tokens, and the context holds %d", len(q.ids), size)
	}
	q.most = size - len(q.ids)
	if q.MaxTokens == nil {
		q.MaxTokens = q.MaxTokens2
	}
	if n := q.MaxTokens; n != nil {
		if *n < 1 {
			return badRequest("max_tokens %d is out of range", *n)
		}
		q.most = min(q.most, *n)
	}
	q.think = q.most - q.most/4 // so that there's room for an answer
	if n := q.ThinkingBudget; n != nil {
		if *n < 0 {
			return badRequest("thinking_token_budget %d is out of range", *n)
		}
		q.think = min(q.think, *n)
	}
	if q.silent() {
		q.think = least
		if n := q.ThinkingBudget; n != nil {
			q.think = min(q.think, *n)
		}
		if least > 0 {
			q.extra = q.think + mostHeads
		}
	}
	return nil
}

// answer is what a chat completion came to.
type answer struct {
	id                       string
	created                  int64
	reasoning, content       strings.Builder
	calls                    []*toolCall
	spoken                   *spokenAnswer // or nil
	finish                   string
	made, thought, reused    int
	returned                 int       // of those reused, how many came back from the host's memory
	known                    int       // how many were held before, if not now: more than reused is what had to be read again
	aside                    int       // of made, what isn't the answer's: reasoning, and heads of messages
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
		err = s.reply(r.Context(), q, a, out)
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
		if a.spoken != nil {
			m["audio"] = a.spoken.message(q.Audio.Format, a.content.String())
		}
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
		line += fmt.Sprintf(" prompt_tokens=%d completion_tokens=%d ttft=%s total=%s reused=%d queued=%s thought=%d finish=%s id=%s guessed=%d right=%d known=%d", len(q.ids), a.made,
			since(a.begin, a.answered), since(a.begin, time.Now()), a.reused, since(a.begin, a.started), a.thought, finish, a.id, a.guessed, a.right, a.known)
		if s.talks.shelf != nil {
			line += fmt.Sprintf(" returned=%d", a.returned)
		}
		if a.spoken != nil {
			line += fmt.Sprintf(" spoken=%dms first_sound=%s", a.spoken.mouth.length.Milliseconds(), since(a.begin, a.spoken.mouth.first))
		}
	}
	s.log.Print(line)
}

// reply makes the reply, and says it if that is asked for. The conversation is free again before all of it is said.
func (s *server) reply(ctx context.Context, q *order, a *answer, out *stream) error {
	if !q.spoken {
		return s.run(ctx, q, a, out)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	a.spoken = s.speak(ctx, q, a, out)
	err := s.run(ctx, q, a, out)
	if err != nil {
		cancel()
	}
	if said := a.spoken.mouth.end(); err == nil {
		err = said
	}
	return err
}

// run waits for the request's turn and makes its reply. out gets it as it comes, if it isn't nil.
func (s *server) run(ctx context.Context, q *order, a *answer, out *stream) error {
	k, err := s.talks.take(ctx, q.ids)
	if err != nil {
		return err
	}
	defer s.talks.give(k)
	a.started, a.known = time.Now(), s.past.of(q.ids)
	defer func() { s.past.add(k.ids) }()
	if e, ok := k.e.(minder); ok && q.spoken { // a guess comes without what the model made of it
		drafts := k.drafts
		k.drafts = 0
		e.mind(true)
		defer func() { k.drafts = drafts; e.mind(false) }()
	}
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
	a.reused, a.returned, a.known = reused, k.returned, max(a.known, reused)
	defer func() { a.guessed, a.right = k.tried, k.right }()
	p := s.newReplier(q, a, out)
	if err := p.make(ctx, k, logits); err != nil {
		return err
	}
	if !p.cut.hit && !p.r.ended() {
		p.say(p.r.end(), true)
	}
	if a.finish == "stop" && len(a.calls) > 0 {
		a.finish = "tool_calls"
	}
	return nil
}

// minder is an engine that can tell what the model made of the last token.
type minder interface {
	mind(on bool)
	minds() []float32
}

// replier makes one reply, and puts it in a and in out as it comes.
type replier struct {
	t    *tokenizer
	q    *order
	a    *answer
	out  *stream // or nil
	r    replyReader
	cut  stopper
	held *constraint // by the request's grammar, or nil
}

func (s *server) newReplier(q *order, a *answer, out *stream) *replier {
	p := &replier{t: s.t, q: q, a: a, out: out, cut: stopper{stops: q.stops}}
	p.r = s.format.reader(&q.chat, "call_"+strings.TrimPrefix(a.id, "chatcmpl-")[:12]+"_")
	if q.grammar != nil {
		p.held = s.t.constrain(q.grammar)
	}
	return p
}

// make picks tokens until the reply ends or has no more room. logits are for the first.
func (p *replier) make(ctx context.Context, k *talk, logits []float32) error {
	a := p.a
	for {
		id, err := p.pick(k, logits)
		if err != nil {
			return err
		}
		heard := p.a.spoken != nil && p.r.(speaker).speaks(id)
		if p.add(id) {
			a.finish = "stop"
			return nil
		}
		if a.made-min(a.aside, p.q.extra) >= p.q.most {
			a.finish = "length"
			return nil
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if logits, err = k.take(ctx, id); errors.Is(err, errFull) {
			a.finish = "length"
			return nil
		} else if err != nil {
			return err
		}
		if heard {
			p.a.spoken.mouth.add(id, k.e.(minder).minds())
		}
	}
}

// speaker is a replyReader that knows which tokens are words to be heard.
type speaker interface{ speaks(id int) bool }

// pick chooses the next token, by logits or, if there are none, by what k has of them. A grammar is for the answer: the reasoning before it is free, but can't be the end.
func (p *replier) pick(k *talk, logits []float32) (int, error) {
	spent := p.a.thought >= p.q.think
	var allow func(id int) bool // any, which saves asking for each
	var only []int
	switch {
	case p.held != nil && p.r.answering():
		allow = p.held.allows
	case p.held != nil || !p.r.answering() && !p.r.reasoning():
		if only = p.r.only(spent, p.held != nil); only == nil {
			allow = func(id int) bool { return p.r.allows(id, spent, p.held != nil) }
		}
	}
	id := -1
	if logits == nil && only == nil && allow == nil && p.q.sampler.few() {
		id = p.q.sampler.first(k.best())
	}
	if id < 0 {
		if logits == nil {
			var err error
			if logits, err = k.answer(); err != nil {
				return 0, err
			}
		}
		id = p.q.sampler.among(logits, only, allow)
	}
	if p.held != nil && p.held.m.err != nil {
		return 0, badRequest("grammar: %v", p.held.m.err)
	}
	if id < 0 {
		return 0, errors.New("no token can be picked")
	}
	if next := p.r.must(spent); next >= 0 {
		id = next
	}
	return id, nil
}

// add puts a token in the reply, and tells if it ends there.
func (p *replier) add(id int) (ends bool) {
	a, r := p.a, p.r
	if a.made++; a.made == 1 {
		a.answered = time.Now()
	}
	answering := r.answering()
	if !answering {
		a.aside++
	}
	d := r.add(id)
	p.say(d, r.ended())
	if r.reasoning() {
		a.thought++
	}
	if p.held != nil && answering {
		p.held.add(id)
	}
	return r.ended() || p.cut.hit || p.held != nil && r.answering() && p.held.m.done(p.held.at)
}

// say passes on what a token added. last is for the reply's end, when nothing has to be held back any more.
func (p *replier) say(d delta, last bool) {
	d.content = p.cut.add(d.content)
	if last || d.call != nil {
		d.content += p.cut.flush()
	}
	if d.call != nil {
		p.a.calls = append(p.a.calls, d.call)
	}
	p.a.reasoning.WriteString(d.reasoning)
	p.a.content.WriteString(d.content)
	if p.out != nil {
		p.out.say(d, len(p.a.calls)-1)
	}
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
	mu    sync.Mutex // the words and their sound come from two sides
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
	o.mu.Lock()
	defer o.mu.Unlock()
	io.WriteString(o.w, "data: ")
	e := json.NewEncoder(o.w)
	e.SetEscapeHTML(false)
	e.Encode(x) // and a line's end
	io.WriteString(o.w, "\n")
	http.NewResponseController(o.w).Flush()
}
