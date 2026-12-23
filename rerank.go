package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// reranker tells how well a passage meets a query, as Qwen3-Reranker does: how likely "yes" is, against "no", as the answer.
// It takes a request at a time.
type reranker struct {
	name    string
	model   reader
	t       *tokenizer
	limit   int       // tokens in a prompt
	yes, no []float32 // what the model's last vector is measured by
	turn    chan struct{}
}

func loadReranker(dir, name string, card int) (*reranker, *encoder, error) {
	s := &reranker{name: name, turn: make(chan struct{}, 1)}
	var err error
	path := filepath.Join(dir, "tokenizer.json")
	if s.t, err = loadQwen3Tokenizer(path); err != nil {
		return nil, nil, err
	}
	yes, ok := s.t.ranks["yes"]
	no, ok2 := s.t.ranks["no"]
	if !ok || !ok2 {
		return nil, nil, fmt.Errorf("%s: no token for yes or for no", path)
	}
	e, err := loadEncoder(dir, card, readQwen3)
	if err != nil {
		return nil, nil, err
	}
	s.model, s.limit = e, e.limit
	s.yes, s.no = make([]float32, e.hidden), make([]float32, e.hidden)
	e.words.row(yes, s.yes)
	e.words.row(no, s.no)
	return s, e, nil
}

// loadQwen3Tokenizer reads a tokenizer.json with Qwen3's pattern, and its control tokens.
func loadQwen3Tokenizer(path string) (*tokenizer, error) {
	t, err := loadByteTokenizer(path, func(s string) int { return nextBy(s, unicode.IsLetter) })
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var file struct {
		Added []struct {
			ID      int
			Content string
		} `json:"added_tokens"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	t.special, t.names = map[string]int{}, map[int]string{}
	for _, x := range file.Added {
		t.special[x.Content], t.names[x.ID] = x.ID, x.Content
	}
	for _, name := range []string{imStart, imEnd, thinkOpen, thinkClose} {
		if _, ok := t.special[name]; !ok {
			return nil, fmt.Errorf("%s: no control token %s", path, name)
		}
	}
	return t, nil
}

const (
	rerankSystem = `Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".`
	rerankTask   = "Given a web search query, retrieve relevant passages that answer the query"
)

// prompt is what the model was trained on. A control token's name in what the caller sends is only letters.
func (s *reranker) prompt(task, query, passage string) []int {
	if strings.TrimSpace(task) == "" {
		task = rerankTask
	}
	ids := s.t.markup(nil, imStart+"system\n"+rerankSystem+imEnd+"\n"+imStart)
	ids = s.t.text(ids, norm.NFC.String("user\n<Instruct>: "+task+"\n<Query>: "+query+"\n<Document>: "+passage))
	return s.t.markup(ids, imEnd+"\n"+imStart+"assistant\n"+thinkOpen+"\n\n"+thinkClose+"\n\n")
}

func (s *reranker) scores(ctx context.Context, prompts [][]int) ([]float64, error) {
	all := make([]float64, len(prompts))
	err := s.model.run(ctx, prompts, func(i int, rows []float32) error {
		last := rows[len(rows)-len(s.yes):]
		all[i] = 1 / (1 + math.Exp(float64(dot(last, s.no)-dot(last, s.yes))))
		if math.IsNaN(all[i]) {
			return errors.New("a score that isn't a number")
		}
		return nil
	})
	return all, err
}

// rerankRequest is one of goinfer's system-one calls, with questions of only one kind: how relevant is a passage, in instructions,
// to the query, in state. criteria is the task.
type rerankRequest struct {
	Model     string `json:"model"`
	State     string `json:"state"`
	Questions map[string]struct {
		Type         string `json:"type"`
		Instructions string `json:"instructions"`
		Criteria     string `json:"criteria"`
	} `json:"questions"`
}

const mostQuestions = 256

func (s *reranker) prepare(body io.Reader) (names []string, prompts [][]int, err error) {
	var q rerankRequest
	if err := decodeStrict(body, &q); err != nil {
		return nil, nil, err
	}
	if q.Model != "" && q.Model != s.name {
		return nil, nil, &apiError{http.StatusNotFound, fmt.Sprintf("no model %q for reranking here, only %q", q.Model, s.name)}
	}
	if strings.TrimSpace(q.State) == "" {
		return nil, nil, badRequest("state, the query, is missing")
	}
	if len(q.Questions) == 0 || len(q.Questions) > mostQuestions {
		return nil, nil, badRequest("questions: 1 to %d are wanted", mostQuestions)
	}
	for name, x := range q.Questions {
		if x.Type != "rerank" {
			return nil, nil, badRequest("question %q: type %q isn't supported: only rerank is", name, x.Type)
		}
		if strings.TrimSpace(x.Instructions) == "" {
			return nil, nil, badRequest("question %q: instructions, the passage, is missing", name)
		}
		names = append(names, name)
	}
	prompts = make([][]int, len(names))
	par(len(names), func(i int) {
		x := q.Questions[names[i]]
		prompts[i] = s.prompt(x.Criteria, q.State, x.Instructions)
	})
	for i, ids := range prompts {
		if len(ids) > s.limit {
			return nil, nil, badRequest("question %q: it has %d tokens with the query, and only %d fit", names[i], len(ids), s.limit)
		}
	}
	return names, prompts, nil
}

func (s *server) rerank(w http.ResponseWriter, r *http.Request) {
	begin := time.Now()
	names, prompts, err := s.reranker.prepare(http.MaxBytesReader(w, r.Body, maxBody))
	var scores []float64
	if err == nil {
		err = inTurn(r.Context(), s.reranker.turn, func() (err error) { scores, err = s.reranker.scores(r.Context(), prompts); return err })
	}
	tokens := count(prompts)
	if err == nil {
		answers := map[string]any{}
		for i, name := range names {
			answers[name] = map[string]any{"type": "rerank", "relevance": scores[i]}
		}
		writeJSON(w, http.StatusOK, map[string]any{"model": s.reranker.name, "answers": answers, "usage": map[string]int{"input_tokens": tokens, "output_tokens": 0}})
	}
	s.readDone(w, r, "/v1/systemone", s.reranker.name, err, len(prompts), tokens, begin)
}
