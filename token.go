package main

import (
	"bufio"
	"bytes"
	"container/heap"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// tokenizer turns text into a model's tokens: byte pairs merged by rank, within the pieces that
// cut makes.
type tokenizer struct {
	pieces  []string // by id
	ranks   map[string]int
	special map[string]int // the control tokens
	names   map[int]string
	ends    []int            // those that end a reply
	cut     func(string) int // gives the length of a text's first piece
}

// textFiles are the files of a checkpoint that a tokenizer is made of.
var textFiles = []string{"tiktoken.model", "tokenizer_config.json", "tokenizer.json"}

// loadTokenizer reads the files of a released checkpoint.
func loadTokenizer(dir string) (*tokenizer, error) {
	path := filepath.Join(dir, textFiles[0])
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	t := &tokenizer{ranks: map[string]int{}, special: map[string]int{}, names: map[int]string{}, cut: next}
	lines := bufio.NewScanner(bytes.NewReader(data))
	for lines.Scan() {
		if lines.Text() == "" {
			continue
		}
		code, rank, _ := strings.Cut(lines.Text(), " ")
		piece, err := base64.StdEncoding.DecodeString(code)
		if n, e := strconv.Atoi(rank); err != nil || e != nil || n != len(t.pieces) || len(piece) == 0 {
			return nil, fmt.Errorf("%s: bad line %d", path, len(t.pieces)+1)
		}
		t.ranks[string(piece)] = len(t.pieces)
		t.pieces = append(t.pieces, string(piece))
	}
	if err := lines.Err(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := t.whole(path); err != nil {
		return nil, err
	}

	path = filepath.Join(dir, textFiles[1])
	if data, err = os.ReadFile(path); err != nil {
		return nil, err
	}
	var c struct {
		Added map[int]struct{ Content string } `json:"added_tokens_decoder"`
	}
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	for id, x := range c.Added {
		if id < len(t.pieces) || x.Content == "" {
			return nil, fmt.Errorf("%s: bad control token %d", path, id)
		}
		t.special[x.Content], t.names[id] = id, x.Content
	}
	for _, name := range []string{imStart, imEnd, endOfText, thinkOpen, thinkClose, callOpen, callClose} {
		if _, ok := t.special[name]; !ok {
			return nil, fmt.Errorf("%s: no control token %s", path, name)
		}
	}
	t.ends = []int{t.special[imEnd], t.special[endOfText]}
	return t, nil
}

// controls reads the control tokens of a tokenizer.json, which must have those that are wanted.
func (t *tokenizer) controls(path string, wanted ...string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var file struct {
		Added []struct {
			ID      int
			Content string
		} `json:"added_tokens"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	t.special, t.names = map[string]int{}, map[int]string{}
	for _, x := range file.Added {
		t.special[x.Content], t.names[x.ID] = x.ID, x.Content
	}
	for _, name := range wanted {
		if _, ok := t.special[name]; !ok {
			return fmt.Errorf("%s: no control token %s", path, name)
		}
	}
	return nil
}

// whole tells whether any text can be made of the pieces.
func (t *tokenizer) whole(path string) error {
	for b := range 256 {
		if _, ok := t.ranks[string([]byte{byte(b)})]; !ok {
			return fmt.Errorf("%s: no token for byte %d", path, b)
		}
	}
	return nil
}

// text adds s to ids as plain text: a control token's name in it is only letters.
func (t *tokenizer) text(ids []int, s string) []int {
	for len(s) > 0 {
		n := t.cut(s)
		ids = t.merge(ids, s[:n])
		s = s[n:]
	}
	return ids
}

// markup adds s to ids with its control tokens as such.
func (t *tokenizer) markup(ids []int, s string) []int {
	for {
		at, found := t.control(s)
		ids = t.text(ids, s[:at])
		if found == "" {
			return ids
		}
		ids, s = append(ids, t.special[found]), s[at+len(found):]
	}
}

// control finds the first control token's name in s, or gives the end of s and no name.
func (t *tokenizer) control(s string) (at int, found string) {
	at = len(s)
	for name := range t.special {
		if i := strings.Index(s, name); i >= 0 && i < at {
			at, found = i, name
		}
	}
	return at, found
}

// piece gives a token's bytes, which may be only part of a character.
func (t *tokenizer) piece(id int) string {
	if id >= 0 && id < len(t.pieces) {
		return t.pieces[id]
	}
	return t.names[id]
}

// ending tells whether a token is one that ends a reply.
func (t *tokenizer) ending(id int) bool { return slices.Contains(t.ends, id) }

func inWord(r rune) bool { return unicode.IsLetter(r) || unicode.IsMark(r) }

// next gives the length of the first piece of s. It stands for the reference's pattern, whose first alternative
// that matches wins:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//	| \s*[\r\n]+ | \s+(?!\S) | \s+
//
// where the fourth starts with an optional space.
func next(s string) int { return nextBy(s, inWord) }

// nextBy is next with something else for what a word is made of.
func nextBy(s string, inWord func(rune) bool) int {
	while := func(from int, f func(rune) bool) int {
		for from < len(s) {
			r, n := utf8.DecodeRuneInString(s[from:])
			if !f(r) {
				break
			}
			from += n
		}
		return from
	}
	if n := shortened(s); n > 0 {
		return n
	}
	first, size := utf8.DecodeRuneInString(s)
	if inWord(first) {
		return while(size, inWord)
	}
	if unicode.IsNumber(first) {
		return size
	}
	if first != '\r' && first != '\n' {
		if end := while(size, inWord); end > size {
			return end
		}
	}
	mark := func(r rune) bool { return !unicode.IsSpace(r) && !inWord(r) && !unicode.IsNumber(r) }
	from := 0
	if first == ' ' {
		from = 1
	}
	if end := while(from, mark); end > from {
		return while(end, func(r rune) bool { return r == '\r' || r == '\n' })
	}
	return spaces(s)
}

// shortened gives the length of the end of a shortened word that s starts with, such as 'll.
func shortened(s string) int {
	if s != "" && s[0] == '\'' {
		for _, end := range []string{"s", "t", "re", "ve", "m", "ll", "d", "ſ"} { // the last is an s to a pattern that ignores case
			if len(s) > len(end) && strings.EqualFold(s[1:1+len(end)], end) {
				return 1 + len(end)
			}
		}
	}
	return 0
}

// spaces gives the length of the first piece of s if it starts with white space: \s*[\r\n]+ | \s+(?!\S) | \s+
func spaces(s string) int {
	end := 0
	for end < len(s) {
		r, n := utf8.DecodeRuneInString(s[end:])
		if !unicode.IsSpace(r) {
			break
		}
		end += n
	}
	if i := strings.LastIndexAny(s[:end], "\r\n"); i >= 0 {
		return i + 1
	}
	if _, last := utf8.DecodeLastRuneInString(s[:end]); end < len(s) && end > last {
		return end - last // the last one goes with what follows
	}
	return end
}

// merge adds a piece's tokens to ids: of all neighbours that make a token together, the lowest rank joins first.
func (t *tokenizer) merge(ids []int, s string) []int {
	if id, ok := t.ranks[s]; ok {
		return append(ids, id)
	}
	// The parts are a list linked by their starts; an end of 0 is a part that was joined to the one before.
	end, before := make([]int, len(s)), make([]int, len(s)+1)
	var pairs pairHeap
	offer := func(a int) {
		if b := end[a]; b < len(s) {
			if rank, ok := t.ranks[s[a:end[b]]]; ok {
				heap.Push(&pairs, pair{rank, a, end[b]})
			}
		}
	}
	for i := range end {
		end[i], before[i+1] = i+1, i
	}
	for i := range end {
		offer(i)
	}
	for len(pairs) > 0 {
		p := heap.Pop(&pairs).(pair)
		b := end[p.at]
		if b == 0 || b >= len(s) || end[b] != p.end {
			continue // one of the two has been joined to something else
		}
		end[p.at], end[b], before[p.end] = p.end, 0, p.at
		offer(p.at)
		if p.at > 0 {
			offer(before[p.at])
		}
	}
	for i := 0; i < len(s); i = end[i] {
		ids = append(ids, t.ranks[s[i:end[i]]])
	}
	return ids
}

type pair struct{ rank, at, end int }

type pairHeap []pair

func (h pairHeap) Len() int { return len(h) }
func (h pairHeap) Less(i, j int) bool {
	return h[i].rank < h[j].rank || h[i].rank == h[j].rank && h[i].at < h[j].at
}
func (h pairHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pairHeap) Push(x any)   { *h = append(*h, x.(pair)) }
func (h *pairHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}
