package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// benchStand is a server with a word for a token, that takes a moment for a prompt and then a millisecond a token.
type benchStand struct {
	mu      sync.Mutex
	prompts map[string]int // how often each came alone
	asked   int
}

func (s *benchStand) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Header.Get("Authorization") != "Bearer k" {
		http.Error(w, "no key", http.StatusUnauthorized)
		return
	}
	if r.URL.Path == "/v1/models" {
		io.WriteString(w, `{"build":"b1","data":[{"id":"other"},{"id":"m","context_length":3000}]}`)
		return
	}
	var q struct {
		Model    string
		Stream   bool
		Most     int `json:"max_tokens"`
		Messages []struct{ Role, Content string }
	}
	if err := json.NewDecoder(r.Body).Decode(&q); err != nil || q.Model != "m" || !q.Stream {
		http.Error(w, "wrong", http.StatusBadRequest)
		return
	}
	words := 0
	for _, m := range q.Messages {
		words += len(strings.Fields(m.Content))
	}
	s.mu.Lock()
	s.asked++
	if len(q.Messages) == 1 {
		s.prompts[q.Messages[0].Content]++
	}
	s.mu.Unlock()
	time.Sleep(5 * time.Millisecond)
	fmt.Fprint(w, `data: {"choices":[{"delta":{"role":"assistant"}}]}`+"\n\n")
	for range q.Most {
		fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"word "}}]}`+"\n\n")
		w.(http.Flusher).Flush()
		time.Sleep(time.Millisecond)
	}
	fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d}}\n\ndata: [DONE]\n\n", words, q.Most)
}

func TestBench(t *testing.T) {
	s := &benchStand{prompts: map[string]int{}}
	h := httptest.NewServer(s)
	defer h.Close()
	b := &bench{url: h.URL, model: "m", key: "k", http: h.Client(), random: rand.New(rand.NewPCG(1, 2))}
	var out strings.Builder
	r, err := b.run(t.Context(), 3, 64000, &out, nil)
	if err != nil {
		t.Fatal(err)
	}
	if r.Model != "m" || r.Build != "b1" || r.Requests != s.asked {
		t.Errorf("model %q, build %q, %d requests of %d", r.Model, r.Build, r.Requests, s.asked)
	}
	var names []string
	for _, x := range r.Cases {
		names = append(names, fmt.Sprintf("%s:%d", x.Name, len(x.Runs)))
		if x.low() <= 0 || x.Unit == "tokens/s" && x.high() > 1000 {
			t.Errorf("%s took %v %s", x.Name, x.Runs, x.Unit)
		}
	}
	// 64,000 tokens don't fit, so the longest is nine tenths of what does.
	want := "read 500:3 read 2000:3 read 2700:2 next turn after it:2 reply, prose:3 reply, explanation:3 reply, code edit:3 reply, JSON:3 reply beside a prompt:2 the prompt beside it:2"
	if got := strings.Join(names, " "); got != want {
		t.Errorf("the cases are\n%s, want\n%s", got, want)
	}
	if n := r.Cases[1].Tokens; n < 1950 || n > 2050 {
		t.Errorf("a prompt of %d tokens, for 2000", n)
	}
	for text, n := range s.prompts {
		if n > 1 && len(strings.Fields(text)) > 300 {
			t.Errorf("a prompt to read came %d times", n)
		}
	}
	b.key = ""
	if _, err := b.run(t.Context(), 1, 100, io.Discard, nil); err == nil || !strings.Contains(err.Error(), "no key") {
		t.Errorf("without the key: %v", err)
	}
	b.key, b.model = "k", "none"
	if _, err := b.run(t.Context(), 1, 100, io.Discard, nil); err == nil {
		t.Error("it timed a model that isn't there")
	}
}

// TestBenchGoin has the benchmark's requests go through goin's own server.
func TestBenchGoin(t *testing.T) {
	h, _, _, _ := testServer(t, "one two three four five"+imEnd)
	b := &bench{url: h.URL, key: "secret", http: h.Client(), random: rand.New(rand.NewPCG(1, 2))}
	if build, room, err := b.find(t.Context()); err != nil || b.model != "test/model" || room != 2000 {
		t.Fatalf("build %q, model %q, room %d, %v", build, b.model, room, err)
	}
	x, err := b.ask(t.Context(), 100, nil, said("user", "hi"))
	if err != nil || x.text != "one two three four five" || x.made < 5 || x.prompt < 5 || x.first <= 0 || x.last < x.first {
		t.Errorf("%+v, %v", x, err)
	}
	if x, err := b.ask(t.Context(), 1, nil, said("user", "hi")); err != nil || x.made != 1 {
		t.Errorf("one token: %+v, %v", x, err)
	}
}

func TestAgainst(t *testing.T) {
	for _, x := range []struct {
		unit     string
		old, now []float64
		want     string
	}{
		{"ms", []float64{100, 101, 102}, []float64{120, 121, 122}, "+20% SLOWER"},
		{"ms", []float64{100, 101, 102}, []float64{80, 81, 82}, "-20% FASTER"},
		{"tokens/s", []float64{100, 101, 102}, []float64{80, 81, 82}, "-20% SLOWER"},
		{"tokens/s", []float64{100, 100}, []float64{120, 130}, "+25% FASTER"},
		{"ms", []float64{100, 101, 125}, []float64{120, 121, 122}, "+20%, within the spread"},
		{"ms", []float64{100, 100}, []float64{102, 102}, "+2%, within the spread"},
	} {
		if got := (&timing{Unit: x.unit, Runs: x.now}).against(&timing{Unit: x.unit, Runs: x.old}); got != x.want {
			t.Errorf("%v %s after %v: %s, want %s", x.now, x.unit, x.old, got, x.want)
		}
	}
}

func TestBetween(t *testing.T) {
	at := time.Now()
	x := &asked{made: 100}
	for i := range 10 {
		x.pieces = append(x.pieces, piece{at.Add(time.Duration(i) * time.Second), 7})
	}
	if v, err := x.between(at, at.Add(4*time.Second)); err != nil || math.Abs(v-10) > 1e-9 {
		t.Errorf("%v tokens/s, %v, want 10", v, err)
	}
	if v, err := x.between(at.Add(5*time.Second), at.Add(time.Minute)); err != nil || math.Abs(v-10) > 1e-9 {
		t.Errorf("%v tokens/s up to its end, %v, want 10", v, err)
	}
	if _, err := x.between(at.Add(time.Minute), at.Add(2*time.Minute)); err == nil {
		t.Error("no overlap, and no error")
	}
}

func TestLastResults(t *testing.T) {
	path := filepath.Join(t.TempDir(), "b.jsonl")
	os.WriteFile(path, []byte(`{"build":"a","cases":[]}`+"\n"+`{"build":"b","cases":[{"name":"x","runs":[1]}]}`+"\n"), 0o600)
	if r, err := lastResults(path); err != nil || r.Build != "b" {
		t.Errorf("%+v, %v", r, err)
	}
	for _, bad := range []string{"", "nonsense", `{"cases":[{"name":"x"}]}`} {
		os.WriteFile(path, []byte(bad), 0o600)
		if _, err := lastResults(path); err == nil {
			t.Errorf("%q was taken", bad)
		}
	}
}
