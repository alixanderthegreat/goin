package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"os/signal"
	"slices"
	"strings"
	"syscall"
	"time"
)

// bench.go: goin bench, which times a running server from outside, through the API that others have too.

const benchUsage = `usage: goin bench [flags] URL

It times the chat model of a running server, such as http://127.0.0.1:11435: how soon a reply starts after prompts of several
lengths, how fast it comes, what the next turn of a conversation waits, and what a prompt and a reply cost each other. Nothing
else should use the server meanwhile. With GOIN_API_KEY set, it sends that key.

`

// bench is a server being timed.
type bench struct {
	url, model, key string
	http            *http.Client
	random          *rand.Rand
	perWord         float64 // tokens
	made            int     // requests
}

// results are what a run of the benchmark found. As JSON on one line they can be kept, and compared with later ones.
type results struct {
	When     string   `json:"when"`
	Model    string   `json:"model"`
	Build    string   `json:"build,omitempty"`
	Requests int      `json:"requests"`
	Cases    []timing `json:"cases"`
}

// timing is one case's outcome in every run.
type timing struct {
	Name   string    `json:"name"`
	Unit   string    `json:"unit"` // ms, for which less is better, or tokens/s
	Tokens int       `json:"tokens,omitempty"`
	Runs   []float64 `json:"runs"`
}

func (t *timing) low() float64  { return slices.Min(t.Runs) }
func (t *timing) high() float64 { return slices.Max(t.Runs) }

func (t *timing) median() float64 {
	x := slices.Sorted(slices.Values(t.Runs))
	return (x[len(x)/2] + x[(len(x)-1)/2]) / 2
}

// against says how this differs from an earlier outcome of the same case. A change counts when no run of the one is among
// the other's, and the medians are more than 3% apart.
func (t *timing) against(old *timing) string {
	change := t.median()/old.median() - 1
	if t.low() <= old.high() && old.low() <= t.high() || math.Abs(change) <= 0.03 {
		return fmt.Sprintf("%+.0f%%, within the spread", 100*change)
	}
	if (change < 0) == (t.Unit == "ms") {
		return fmt.Sprintf("%+.0f%% FASTER", 100*change)
	}
	return fmt.Sprintf("%+.0f%% SLOWER", 100*change)
}

func benchmark(args []string) error {
	f := flag.NewFlagSet("bench", flag.ExitOnError)
	model := f.String("model", "", "the model's `name` (default the first that the server lists)")
	runs := f.Int("runs", 5, "how `often` to time each case; the slow ones go half as often")
	longest := f.Int("longest", 64000, "`tokens` of the longest prompt")
	save := f.String("json", "", "the `file` to add the results to, as a line of JSON; - is standard output")
	before := f.String("against", "", "a `file` of earlier results, to compare with its last line; - is standard input")
	f.Usage = func() {
		fmt.Fprint(f.Output(), benchUsage)
		f.PrintDefaults()
	}
	f.Parse(args)
	if f.NArg() != 1 || *runs < 1 || *longest < 1 {
		f.Usage()
		os.Exit(2)
	}
	var old *results
	if *before != "" {
		var err error
		if old, err = lastResults(*before); err != nil {
			return err
		}
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	b := &bench{url: strings.TrimSuffix(strings.TrimSuffix(f.Arg(0), "/"), "/v1"), model: *model, key: os.Getenv("GOIN_API_KEY"),
		http: &http.Client{}, random: rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))}
	// The table goes to standard error, so that the JSON can be piped on.
	r, err := b.run(ctx, *runs, *longest, os.Stderr, old)
	if err != nil {
		return err
	}
	if *save == "" {
		return nil
	}
	line, err := json.Marshal(r)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	if *save == "-" {
		_, err = os.Stdout.Write(line)
		return err
	}
	file, err := os.OpenFile(*save, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, err = file.Write(line)
	return errors.Join(err, file.Close())
}

func lastResults(path string) (*results, error) {
	var data []byte
	var err error
	if path == "-" {
		data, err = io.ReadAll(os.Stdin)
	} else {
		data, err = os.ReadFile(path)
	}
	if err != nil {
		return nil, err
	}
	data = bytes.TrimSpace(data)
	r := &results{}
	if err := json.Unmarshal(data[bytes.LastIndexByte(data, '\n')+1:], r); err != nil {
		return nil, fmt.Errorf("%s: its last line isn't a benchmark's results: %w", path, err)
	}
	for _, t := range r.Cases {
		if len(t.Runs) == 0 {
			return nil, fmt.Errorf("%s: %s has no runs", path, t.Name)
		}
	}
	return r, nil
}

// run times all cases, and prints each when it is done.
func (b *bench) run(ctx context.Context, runs, longest int, out io.Writer, old *results) (*results, error) {
	build, room, err := b.find(ctx)
	if err != nil {
		return nil, err
	}
	r := &results{When: time.Now().UTC().Format(time.RFC3339), Model: b.model, Build: build}
	fmt.Fprintf(out, "%s %s\n%-26s %10s %10s %10s\n", r.Model, r.Build, "", "median", "lowest", "highest")
	add := func(t timing) {
		r.Cases = append(r.Cases, t)
		note := ""
		if t.Unit == "ms" && t.Tokens > 0 {
			note = fmt.Sprintf("  %.0f tokens/s", 1000*float64(t.Tokens)/t.median())
		}
		if old != nil {
			for i := range old.Cases {
				if o := &old.Cases[i]; o.Name == t.Name && o.Unit == t.Unit {
					note += "  " + t.against(o)
				}
			}
		}
		fmt.Fprintf(out, "%-26s %10.0f %10.0f %10.0f %s%s\n", t.Name, t.median(), t.low(), t.high(), t.Unit, note)
	}

	// The first request wakes the cards up, and tells how many tokens a word is.
	const words = 1000
	first, err := b.ask(ctx, 1, nil, said("user", b.text(words)))
	if err != nil {
		return nil, err
	}
	b.perWord = float64(first.prompt) / words

	few := (runs + 1) / 2
	for _, n := range []int{500, 2000, 16000} {
		if n >= longest || room > 0 && n > room*9/10 {
			continue
		}
		t := timing{Name: fmt.Sprintf("read %d", n), Unit: "ms"}
		times := runs
		if n > 2000 {
			times = few
		}
		for range times {
			x, err := b.ask(ctx, 1, nil, said("user", b.tokens(n)))
			if err != nil {
				return nil, err
			}
			t.Runs, t.Tokens = append(t.Runs, x.first), x.prompt-x.cached
		}
		add(t)
	}

	if room > 0 {
		longest = min(longest, room*9/10)
	}
	long, next := timing{Name: fmt.Sprintf("read %d", longest), Unit: "ms"}, timing{Name: "next turn after it", Unit: "ms"}
	for range few {
		talk := []message{said("user", b.tokens(longest))}
		x, err := b.ask(ctx, 1, nil, talk...)
		if err != nil {
			return nil, err
		}
		long.Runs, long.Tokens = append(long.Runs, x.first), x.prompt-x.cached
		y, err := b.ask(ctx, 1, nil, append(talk, said("assistant", x.text), said("user", b.text(30)))...)
		if err != nil {
			return nil, err
		}
		next.Runs = append(next.Runs, y.first)
	}
	add(long)
	add(next)

	for _, x := range replies {
		t := timing{Name: "reply, " + x.name, Unit: "tokens/s"}
		for range runs {
			a, err := b.ask(ctx, 256, nil, said("user", x.prompt))
			if err != nil {
				return nil, err
			}
			if a.made < 2 || a.last <= a.first {
				return nil, fmt.Errorf("%s: a reply of %d tokens can't be timed", t.Name, a.made)
			}
			t.Runs = append(t.Runs, 1000*float64(a.made-1)/(a.last-a.first))
		}
		add(t)
	}

	reply, read := timing{Name: "reply beside a prompt", Unit: "tokens/s"}, timing{Name: "the prompt beside it", Unit: "ms"}
	for range few {
		speed, x, err := b.beside(ctx, min(16000, longest))
		if err != nil {
			return nil, err
		}
		reply.Runs = append(reply.Runs, speed)
		read.Runs, read.Tokens = append(read.Runs, x.first), x.prompt-x.cached
	}
	add(reply)
	add(read)
	r.Requests = b.made
	return r, nil
}

// beside has a prompt of so many tokens read while a reply is made, and gives the reply's speed in that time.
func (b *bench) beside(ctx context.Context, tokens int) (speed float64, read *asked, err error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	type outcome struct {
		x   *asked
		err error
	}
	started, ended := make(chan struct{}), make(chan outcome, 1)
	b.made++ // ask counts in one goroutine only
	go func() {
		x, err := b.send(ctx, 1024, started, said("user", "Write a long story about a lighthouse keeper. Don't stop early."))
		ended <- outcome{x, err}
	}()
	select {
	case <-started:
	case o := <-ended:
		return 0, nil, errors.Join(errors.New("the reply ended before it could be timed"), o.err)
	}
	prompt := said("user", b.tokens(tokens))
	from := time.Now()
	if read, err = b.ask(ctx, 1, nil, prompt); err != nil {
		return 0, nil, err
	}
	to := from.Add(time.Duration(read.first * float64(time.Millisecond)))
	o := <-ended
	if o.err != nil {
		return 0, nil, o.err
	}
	speed, err = o.x.between(from, to)
	return speed, read, err
}

// asked is what came of a request. Times are in ms from when it was sent.
type asked struct {
	text                 string
	first, last          float64
	prompt, cached, made int // tokens, as the server counts them
	pieces               []piece
}

// piece is a bit of the reply, and when it came.
type piece struct {
	at   time.Time
	size int // characters
}

// between gives a reply's tokens a second in a stretch of time. A server says how many tokens the whole has, so they are
// shared out by its characters.
func (x *asked) between(from, to time.Time) (float64, error) {
	all, in := 0, 0
	var end time.Time
	for _, p := range x.pieces {
		all += p.size
		if p.at.After(from) && !p.at.After(to) {
			in += p.size
		}
		end = p.at
	}
	if end.Before(to) {
		to = end
	}
	if in == 0 || !to.After(from) {
		return 0, errors.New("the reply and the prompt didn't overlap")
	}
	return float64(x.made) * float64(in) / float64(all) / to.Sub(from).Seconds(), nil
}

func said(role, text string) message {
	raw, _ := json.Marshal(text)
	return message{Role: role, Content: raw}
}

func (b *bench) ask(ctx context.Context, most int, started chan<- struct{}, talk ...message) (*asked, error) {
	b.made++
	return b.send(ctx, most, started, talk...)
}

// send asks for a reply of at most so many tokens, without reasoning and always the most likely. It closes started, if there
// is one, when the reply starts.
func (b *bench) send(ctx context.Context, most int, started chan<- struct{}, talk ...message) (*asked, error) {
	type turn struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	turns := make([]turn, len(talk))
	for i, m := range talk {
		turns[i] = turn{m.Role, m.Content}
	}
	body, err := json.Marshal(map[string]any{"model": b.model, "messages": turns, "max_tokens": most, "temperature": 0, "stream": true,
		"stream_options": map[string]bool{"include_usage": true}, "chat_template_kwargs": map[string]bool{"enable_thinking": false}})
	if err != nil {
		return nil, err
	}
	x := &asked{}
	sent := time.Now()
	resp, err := b.call(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var text strings.Builder
	lines := bufio.NewScanner(resp.Body)
	lines.Buffer(nil, 1<<20)
	for lines.Scan() {
		data, ok := strings.CutPrefix(lines.Text(), "data:")
		if data = strings.TrimSpace(data); !ok || data == "[DONE]" {
			continue
		}
		var got struct {
			Choices []struct {
				Delta struct {
					Content   string `json:"content"`
					Reasoning string `json:"reasoning_content"`
				} `json:"delta"`
				Finish string `json:"finish_reason"`
			} `json:"choices"`
			Usage *struct {
				Prompt  int `json:"prompt_tokens"`
				Made    int `json:"completion_tokens"`
				Details struct {
					Cached int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &got); err != nil {
			return nil, fmt.Errorf("the server's stream: %w", err)
		}
		if got.Error != nil {
			return nil, errors.New(got.Error.Message)
		}
		now := time.Now()
		for _, c := range got.Choices {
			size := len(c.Delta.Content) + len(c.Delta.Reasoning)
			// A single token may have no text yet: then the end is the first sign of it.
			if size == 0 && c.Finish == "" {
				continue
			}
			if x.last = float64(now.Sub(sent).Microseconds()) / 1000; x.first == 0 {
				if x.first = x.last; started != nil {
					close(started)
				}
			}
			x.pieces = append(x.pieces, piece{now, size})
			text.WriteString(c.Delta.Content)
		}
		if u := got.Usage; u != nil {
			x.prompt, x.made, x.cached = u.Prompt, u.Made, u.Details.Cached
		}
	}
	if err := lines.Err(); err != nil {
		return nil, err
	}
	if x.first == 0 || x.prompt == 0 {
		return nil, errors.New("the server's stream has no reply, or no usage")
	}
	x.text = text.String()
	return x, nil
}

func (b *bench) call(ctx context.Context, method, path string, body []byte) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, b.url+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if b.key != "" {
		req.Header.Set("Authorization", "Bearer "+b.key)
	}
	resp, err := b.http.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1000))
		return nil, fmt.Errorf("%s: %s: %s", path, resp.Status, bytes.TrimSpace(raw))
	}
	return resp, nil
}

// find asks the server for its model. Other servers may not tell their build, nor how much context there is.
func (b *bench) find(ctx context.Context) (build string, room int, err error) {
	resp, err := b.call(ctx, http.MethodGet, "/v1/models", nil)
	if err != nil {
		return "", 0, err
	}
	defer resp.Body.Close()
	var got struct {
		Build string `json:"build"`
		Data  []struct {
			ID      string `json:"id"`
			Context int    `json:"context_length"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		return "", 0, fmt.Errorf("/v1/models: %w", err)
	}
	for _, m := range got.Data {
		if b.model == "" || b.model == m.ID {
			b.model = m.ID
			return got.Build, m.Context, nil
		}
	}
	return "", 0, fmt.Errorf("the server has no model %q", b.model)
}

// tokens gives new text of about so many.
func (b *bench) tokens(n int) string { return b.text(int(float64(n) / b.perWord)) }

// text gives sentences of common words by chance: no server has seen them before, so it can't have kept anything of them.
func (b *bench) text(words int) string {
	all := strings.Fields(commonWords)
	var s strings.Builder
	for left := 0; words > 0; words-- {
		w := all[b.random.IntN(len(all))]
		if left == 0 {
			left = 6 + b.random.IntN(12)
			w = strings.ToUpper(w[:1]) + w[1:]
		}
		s.WriteString(w)
		if left--; left == 0 || words == 1 {
			s.WriteByte('.')
		}
		s.WriteByte(' ')
	}
	return s.String()
}

const commonWords = `time year people way day man thing woman life child world school state family student group country problem hand
part place case week company system program question work government number night point home water room mother area money story fact month
lot right study book eye job word business issue side kind head house service friend father power hour game line end member law car city
community name president team minute idea body information back parent face level office door health person art war history party result
change morning reason research girl guy moment air teacher force education foot boy age policy process music market sense nation plan
college interest death experience effect use class control field development role effort rate heart drug show leader light voice wife
police mind price report decision son view relationship town road arm difference value building action season society tax director
position player record paper space ground form event matter center couple site project activity star table need court oil situation cost
industry figure street image phone data picture practice piece land product doctor wall patient worker news test movie north love
the of and to in that for with on as at by from about into over after under again there when where which while because before between
have make know take see come think look want give find tell ask seem feel try leave call keep begin help talk turn start might play run
move like live believe hold bring happen write provide sit stand lose pay meet include continue set learn lead understand watch follow
stop create speak read allow add spend grow open walk win offer remember consider appear buy wait serve die send expect build stay fall`

// replies are from hard to guess to easy.
var replies = []struct{ name, prompt string }{
	{"prose", "Write a short story about a clockmaker who finds a door in an old tower."},
	{"explanation", "Explain how vaccines train the immune system, for a curious teenager."},
	{"code edit", "Rename the variable `total` to `sum` and give back the whole file, with nothing else changed:\n\n" + benchCode},
	{"JSON", "Give a JSON list of the 12 months, each with the fields name, number, days and season (in the north). Only the JSON."},
}

const benchCode = "```go\n" + `package stats

// Mean gives the average of the values, or 0 if there are none.
func Mean(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	total := 0.0
	for _, v := range values {
		total += v
	}
	return total / float64(len(values))
}

// Variance gives how far the values lie from their average, squared.
func Variance(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	mean, total := Mean(values), 0.0
	for _, v := range values {
		total += (v - mean) * (v - mean)
	}
	return total / float64(len(values))
}

// Running gives the sum up to each of the values.
func Running(values []float64) []float64 {
	total, all := 0.0, make([]float64, len(values))
	for i, v := range values {
		total += v
		all[i] = total
	}
	return all
}
` + "```\n"
