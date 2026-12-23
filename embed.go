package main

import (
	"container/heap"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode/utf8"
)

// reader is the model that an embedder or a reranker runs.
type reader interface {
	run(ctx context.Context, texts [][]int, f func(i int, rows []float32) error) error
}

// embedder turns texts into vectors that are near each other if the texts are alike, as sentence-transformers does with
// EmbeddingGemma 2. It takes a request at a time.
type embedder struct {
	name    string
	model   reader
	t       *gemmaTokenizer
	prompts map[string]string
	limit   int // tokens in a text
	hidden  int
	project []float32 // [out][hidden]
	turn    chan struct{}
}

func loadEmbedder(dir, name string, card int) (*embedder, *encoder, error) {
	s := &embedder{name: name, turn: make(chan struct{}, 1)}
	path := filepath.Join(dir, "config_sentence_transformers.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var file struct{ Prompts map[string]string }
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	s.prompts = file.Prompts
	if s.t, err = loadGemmaTokenizer(filepath.Join(dir, "tokenizer.json")); err != nil {
		return nil, nil, err
	}
	e, err := loadEncoder(dir, card, readGemma)
	if err != nil {
		return nil, nil, err
	}
	s.model, s.limit, s.hidden, s.project = e, e.limit, e.hidden, e.project
	return s, e, nil
}

// tokens gives a text's, with the prompt before it and the model's own two around it. A text that is too long is cut if cut is
// set.
func (s *embedder) tokens(prompt, text string, cut bool) ([]int, error) {
	ids := s.t.text([]int{s.t.begin}, prompt+text)
	if n := len(ids) + 1; n > s.limit {
		if !cut {
			return nil, badRequest("it has %d tokens, and only %d fit: truncate cuts it", n, s.limit)
		}
		ids = ids[:s.limit-1]
	}
	return append(ids, s.t.end), nil
}

// embed gives each text's vector, of length 1: the mean of its tokens' vectors, the prompt's and the model's own two included.
func (s *embedder) embed(ctx context.Context, texts [][]int) ([][]float32, error) {
	out := len(s.project) / s.hidden
	all := make([][]float32, len(texts))
	err := s.model.run(ctx, texts, func(i int, rows []float32) error {
		sum := make([]float32, s.hidden)
		for row := range slices.Chunk(rows, s.hidden) {
			axpy(sum, row, 1)
		}
		// The projection is linear, so the mean can go through it in place of every token.
		y := make([]float32, out)
		for j := range y {
			y[j] = dot(s.project[j*s.hidden:][:s.hidden], sum)
		}
		all[i] = y
		return unit(y)
	})
	return all, err
}

func unit(x []float32) error {
	sum := 0.0
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	if !(sum > 0) || math.IsInf(sum, 0) {
		return errors.New("a vector without a direction")
	}
	by := 1 / math.Sqrt(sum)
	for i := range x {
		x[i] = float32(float64(x[i]) * by)
	}
	return nil
}

// embedRequest is OpenAI's, with three fields of goinfer's: task and input_type name a prompt of the model's, and truncate
// has a long text cut instead of refused.
type embedRequest struct {
	Model      string          `json:"model"`
	Input      json.RawMessage `json:"input"`
	Format     string          `json:"encoding_format"`
	Dimensions int             `json:"dimensions"`
	Task       string          `json:"task"`
	InputType  string          `json:"input_type"`
	Truncate   bool            `json:"truncate"`
	User       string          `json:"user"`
}

const mostTexts = 2048

// embedSizes are the lengths that goinfer found a vector can be cut to and still find what it should.
var embedSizes = []int{0, 512, 768}

func (s *embedder) prepare(body io.Reader) (q embedRequest, texts [][]int, err error) {
	if err := decodeStrict(body, &q); err != nil {
		return q, nil, err
	}
	if q.Model != "" && q.Model != s.name {
		return q, nil, &apiError{http.StatusNotFound, fmt.Sprintf("no model %q for embeddings here, only %q", q.Model, s.name)}
	}
	var all []string
	if json.Unmarshal(q.Input, &all) != nil {
		all = make([]string, 1)
		if json.Unmarshal(q.Input, &all[0]) != nil {
			return q, nil, badRequest("input must be a text or a list of texts")
		}
	}
	if len(all) == 0 || len(all) > mostTexts || string(q.Input) == "null" {
		return q, nil, badRequest("input: 1 to %d texts are wanted", mostTexts)
	}
	if q.Format != "" && q.Format != "float" && q.Format != "base64" {
		return q, nil, badRequest("encoding_format %q isn't supported: only float and base64 are", q.Format)
	}
	if !slices.Contains(embedSizes, q.Dimensions) {
		return q, nil, badRequest("dimensions: only 512 and 768 are supported")
	}
	name := q.Task
	if name == "" {
		name = q.InputType
		if name != "" && name != "query" && name != "document" {
			return q, nil, badRequest("input_type must be query or document")
		}
	}
	prompt := ""
	if name != "" && name != "none" {
		var ok bool
		if prompt, ok = s.prompts[name]; !ok {
			return q, nil, badRequest("no task %q in this model", name)
		}
	}
	texts = make([][]int, len(all))
	errs := make([]error, len(all))
	par(len(all), func(i int) { texts[i], errs[i] = s.tokens(prompt, all[i], q.Truncate) })
	for i, err := range errs {
		if err != nil {
			return q, nil, badRequest("input %d: %v", i, err)
		}
	}
	return q, texts, nil
}

// decodeStrict reads a request, and refuses what isn't known rather than pass over it.
func decodeStrict(body io.Reader, x any) error {
	d := json.NewDecoder(body)
	d.DisallowUnknownFields()
	if err := d.Decode(x); err != nil {
		var large *http.MaxBytesError
		if errors.As(err, &large) {
			return &apiError{http.StatusRequestEntityTooLarge, "the request is too large"}
		}
		return badRequest("the request can't be read: %v", err)
	}
	return nil
}

func (s *server) embeddings(w http.ResponseWriter, r *http.Request) {
	begin := time.Now()
	q, texts, err := s.embed.prepare(http.MaxBytesReader(w, r.Body, maxBody))
	var vectors [][]float32
	if err == nil {
		err = inTurn(r.Context(), s.embed.turn, func() (err error) { vectors, err = s.embed.embed(r.Context(), texts); return err })
	}
	tokens := count(texts)
	if err == nil {
		data := make([]any, len(vectors))
		for i, x := range vectors {
			if q.Dimensions > 0 && q.Dimensions < len(x) {
				x = x[:q.Dimensions]
				err = errors.Join(err, unit(x))
			}
			var v any = x
			if q.Format == "base64" {
				raw := make([]byte, 0, 4*len(x))
				for _, v := range x {
					raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(v))
				}
				v = base64.StdEncoding.EncodeToString(raw)
			}
			data[i] = map[string]any{"object": "embedding", "index": i, "embedding": v}
		}
		if err == nil {
			writeJSON(w, http.StatusOK, map[string]any{"object": "list", "model": s.embed.name, "data": data,
				"usage": map[string]int{"prompt_tokens": tokens, "total_tokens": tokens}})
		}
	}
	s.readDone(w, r, "/v1/embeddings", s.embed.name, err, len(texts), tokens, begin)
}

// inTurn runs f when those before it are done.
func inTurn(ctx context.Context, turn chan struct{}, f func() error) error {
	select {
	case turn <- struct{}{}:
		defer func() { <-turn }()
		return f()
	case <-ctx.Done():
		return ctx.Err()
	}
}

func count(texts [][]int) (n int) {
	for _, ids := range texts {
		n += len(ids)
	}
	return n
}

// readDone tells the caller of an error, and the log, in counts and times, of the request.
func (s *server) readDone(w http.ResponseWriter, r *http.Request, path, name string, err error, texts, tokens int, begin time.Time) {
	status := http.StatusOK
	if err != nil {
		known := s.known(r.Context(), err)
		status = known.status
		writeError(w, known)
	}
	s.log.Printf("request: POST %s model=%s status=%d texts=%d tokens=%d total=%dms", path, name, status, texts, tokens, time.Since(begin).Milliseconds())
}

// gemmaTokenizer turns text into Gemma's tokens: characters, or the bytes of one that has no token, merged in the order of its
// list of pairs. A control token's name in a text is that token, as the reference has it.
type gemmaTokenizer struct {
	ids        map[string]int
	pairs      map[uint64]gemmaPair
	special    []gemmaSpecial
	begin, end int
	bytes      [256]int
}

type gemmaPair struct{ rank, id int32 }

type gemmaSpecial struct {
	name string
	id   int
}

func loadGemmaTokenizer(path string) (*gemmaTokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var file struct {
		Model struct {
			Vocab  map[string]int
			Merges [][2]string
		}
		Added []struct {
			ID      int
			Content string
		} `json:"added_tokens"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	t := &gemmaTokenizer{ids: file.Model.Vocab, pairs: make(map[uint64]gemmaPair, len(file.Model.Merges)), begin: -1, end: -1}
	for i, m := range file.Model.Merges {
		a, ok := t.ids[m[0]]
		b, ok2 := t.ids[m[1]]
		id, ok3 := t.ids[m[0]+m[1]]
		if !ok || !ok2 || !ok3 {
			return nil, fmt.Errorf("%s: merge %d is of no tokens", path, i)
		}
		t.pairs[pairOf(a, b)] = gemmaPair{int32(i), int32(id)}
	}
	for b := range t.bytes {
		id, ok := t.ids[fmt.Sprintf("<0x%02X>", b)]
		if !ok {
			return nil, fmt.Errorf("%s: no token for byte %d", path, b)
		}
		t.bytes[b] = id
	}
	for _, x := range file.Added {
		if x.Content == "" {
			return nil, fmt.Errorf("%s: control token %d has no name", path, x.ID)
		}
		t.special = append(t.special, gemmaSpecial{x.Content, x.ID})
		switch x.Content {
		case "<bos>":
			t.begin = x.ID
		case "<eos>":
			t.end = x.ID
		}
	}
	if t.begin < 0 || t.end < 0 {
		return nil, fmt.Errorf("%s: no <bos> or no <eos>", path)
	}
	// Of two that start at the same place the longer one counts.
	slices.SortFunc(t.special, func(a, b gemmaSpecial) int { return len(b.name) - len(a.name) })
	return t, nil
}

func pairOf(a, b int) uint64 { return uint64(a)<<32 | uint64(b) }

// text adds s to ids.
func (t *gemmaTokenizer) text(ids []int, s string) []int {
	places := make([]int, len(t.special)) // where each is next, from the start of s
	for i, x := range t.special {
		places[i] = strings.Index(s, x.name)
	}
	for at := 0; ; {
		best := -1
		for i, x := range t.special {
			if places[i] >= 0 && places[i] < at { // it was inside another
				if places[i] = strings.Index(s[at:], x.name); places[i] >= 0 {
					places[i] += at
				}
			}
			if places[i] >= 0 && (best < 0 || places[i] < places[best]) {
				best = i
			}
		}
		if best < 0 {
			return t.merge(ids, s[at:])
		}
		ids = append(t.merge(ids, s[at:places[best]]), t.special[best].id)
		at = places[best] + len(t.special[best].name)
	}
}

func (t *gemmaTokenizer) merge(ids []int, s string) []int {
	if s == "" {
		return ids
	}
	// The tokens are a list linked by their places; one that was joined to the one before is -1.
	at := make([]int, 0, len(s))
	for i, r := range s {
		size := utf8.RuneLen(r)
		if r == utf8.RuneError {
			_, size = utf8.DecodeRuneInString(s[i:])
		}
		c := s[i : i+size]
		if r == ' ' {
			c = "▁"
		}
		if id, ok := t.ids[c]; ok {
			at = append(at, id)
			continue
		}
		for _, b := range []byte(c) {
			at = append(at, t.bytes[b])
		}
	}
	n := len(at)
	after, before := make([]int, n), make([]int, n+1)
	for i := range after {
		after[i], before[i+1] = i+1, i
	}
	var pairs pairHeap
	offer := func(a int) {
		if b := after[a]; b < n {
			if p, ok := t.pairs[pairOf(at[a], at[b])]; ok {
				heap.Push(&pairs, pair{int(p.rank), a, b})
			}
		}
	}
	for i := range n {
		offer(i)
	}
	for len(pairs) > 0 {
		p := heap.Pop(&pairs).(pair)
		a, b := p.at, p.end
		if at[a] < 0 || after[a] != b {
			continue
		}
		m, ok := t.pairs[pairOf(at[a], at[b])]
		if !ok || int(m.rank) != p.rank {
			continue // one of the two is something else by now
		}
		at[a], at[b], after[a], before[after[b]] = int(m.id), -1, after[b], a
		offer(a)
		if a > 0 {
			offer(before[a])
		}
	}
	for i := 0; i < n; i = after[i] {
		ids = append(ids, at[i])
	}
	return ids
}
