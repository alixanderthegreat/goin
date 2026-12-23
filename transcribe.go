package main

import (
	"bytes"
	"cmp"
	"compress/zlib"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// listener is the model that a transcriber runs.
type listener interface {
	hear(mels []float32) error
	read(ids []int, at int) ([]float32, error)
}

// transcriber turns sound into text, as transformers' generate does for Whisper with OpenAI's own thresholds.
type transcriber struct {
	model      listener
	t          *tokenizer
	mels, size int // the bands of a window, and the tokens there is room for
	r          whisperRules
}

// whisperRules is a checkpoint's generation_config.json.
type whisperRules struct {
	Start         int            `json:"decoder_start_token_id"`
	End           int            `json:"eos_token_id"`
	NoTimes       int            `json:"no_timestamps_token_id"` // the times are the tokens after it, 20 ms apart
	Before        int            `json:"prev_sot_token_id"`      // goes before the text of earlier windows
	Most          int            `json:"max_length"`
	FirstTime     *int           `json:"max_initial_timestamp_index"`
	Languages     map[string]int `json:"lang_to_id"`
	Tasks         map[string]int `json:"task_to_id"`
	Suppress      []int          `json:"suppress_tokens"`
	SuppressFirst []int          `json:"begin_suppress_tokens"`
}

const taskTranscribe = "transcribe"

func (r *whisperRules) check(vocab int) error {
	in := func(id int) bool { return id > 0 && id < vocab }
	ok := in(r.Start) && in(r.End) && in(r.NoTimes+1) && r.End < r.NoTimes && in(r.Before) && r.Most > 0 && len(r.Languages) > 0 && in(r.Tasks[taskTranscribe])
	for _, id := range slices.Concat(r.Suppress, r.SuppressFirst) {
		ok = ok && id >= 0 && id < vocab
	}
	for _, id := range r.Languages {
		ok = ok && in(id)
	}
	if !ok {
		return fmt.Errorf("unsupported: only a multilingual model's rules are, with all of its control tokens")
	}
	return nil
}

func loadTranscriber(dir string, card int) (*transcriber, *whisper, error) {
	path := filepath.Join(dir, "generation_config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	s := &transcriber{}
	if err := json.Unmarshal(data, &s.r); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	if s.r.Before == 0 && len(s.r.Suppress) > 1 { // an older checkpoint doesn't name it
		s.r.Before = s.r.Suppress[len(s.r.Suppress)-2]
	}
	if s.t, err = loadByteTokenizer(filepath.Join(dir, "tokenizer.json"), nextWhisper); err != nil {
		return nil, nil, err
	}
	w, err := loadWhisper(dir, card)
	if err != nil {
		return nil, nil, err
	}
	s.model, s.mels, s.size = w, w.c.Mels, w.c.Size
	if err := s.r.check(w.c.Vocab); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	return s, w, nil
}

// loadByteTokenizer reads the vocabulary of a tokenizer.json, whose ids are its ranks. The file writes a byte as a letter.
func loadByteTokenizer(path string, cut func(string) int) (*tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var file struct {
		Model struct{ Vocab map[string]int }
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	letters, more := map[rune]byte{}, rune(256)
	for b := range 256 {
		r := rune(b)
		if !(r >= '!' && r <= '~' || r >= '¡' && r <= '¬' || r >= '®' && r <= 'ÿ') { // it can't be seen
			r = more
			more++
		}
		letters[r] = byte(b)
	}
	t := &tokenizer{pieces: make([]string, len(file.Model.Vocab)), ranks: map[string]int{}, cut: cut}
	for word, id := range file.Model.Vocab {
		piece := make([]byte, 0, len(word))
		for _, r := range word {
			b, ok := letters[r]
			if !ok {
				return nil, fmt.Errorf("%s: %q isn't made of bytes", path, word)
			}
			piece = append(piece, b)
		}
		if id < 0 || id >= len(t.pieces) || t.pieces[id] != "" {
			return nil, fmt.Errorf("%s: bad token %q", path, word)
		}
		if len(piece) > 0 { // one is empty
			t.pieces[id], t.ranks[string(piece)] = string(piece), id
		}
	}
	return t, t.whole(path)
}

// nextWhisper gives the length of the first piece of s, by GPT-2's pattern:
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
func nextWhisper(s string) int {
	for _, end := range []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"} {
		if strings.HasPrefix(s, end) {
			return len(end)
		}
	}
	from := 0
	if s[0] == ' ' {
		from = 1
	}
	for _, kind := range []func(rune) bool{unicode.IsLetter, unicode.IsNumber,
		func(r rune) bool { return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) }} {
		if end := from + while(s[from:], kind); end > from {
			return end
		}
	}
	end := while(s, unicode.IsSpace)
	if _, last := utf8.DecodeLastRuneInString(s[:end]); end < len(s) && end > last {
		return end - last // the last one goes with what follows
	}
	return end
}

// while gives how much of the start of s is made of runes that f likes.
func while(s string, f func(rune) bool) int {
	if i := strings.IndexFunc(s, func(r rune) bool { return !f(r) }); i >= 0 {
		return i
	}
	return len(s)
}

// segment is some text and its place in the recording, in seconds.
type segment struct {
	start, end float64
	ids        []int
	*take
	at int // the frame its window starts at
}

// take is one try at a window.
type take struct {
	ids         []int
	temperature float64
	sure        float64 // the mean of the tokens' log probabilities
	silent      float64 // how likely nobody speaks
	repeats     float64 // how much shorter the tokens can be packed
}

// hint is what a caller says about a recording.
type hint struct {
	language    string
	prompt      string
	temperature float64
	random      *rand.Rand
}

const (
	timeStep   = 0.02 // seconds between two times
	timeFrames = 2    // and frames
)

// OpenAI's thresholds. A take that repeats itself or is unsure is tried again, with more left to chance.
const (
	mostRepeats = 2.4
	leastSure   = -1.0
	mostSilent  = 0.6
	leastOdds   = 50 // tokens to pick from
)

var temperatures = []float64{0, 0.2, 0.4, 0.6, 0.8, 1}

// run gives the text of a recording and the language spoken in it.
func (s *transcriber) run(ctx context.Context, sound []float32, h hint) (all []segment, language string, err error) {
	if len(sound) == 0 {
		return nil, h.language, nil
	}
	tries := temperatures
	if h.temperature > 0 {
		tries = []float64{h.temperature}
	}
	var given []int
	if p := strings.TrimSpace(h.prompt); p != "" {
		// Only the last tokens count, and reading a long text's would take a while.
		if len(p) > 1<<16 {
			p = strings.ToValidUTF8(p[len(p)-1<<16:], "")
		}
		given = s.t.text(nil, " "+p)
	}
	mels, frames := melsOf(sound, s.mels)
	loud := newLoudness(sound)
	first := s.r.NoTimes + 1
	var task []int
	before, keep := given, true
	for at := 0; at < frames; {
		if err := ctx.Err(); err != nil {
			return nil, "", err
		}
		n := min(frames-at, windowFrames)
		w := loud.window(at, n)
		if w.skip > 0 {
			at += w.skip
			continue
		}
		if err := s.model.hear(melWindow(mels, frames, at)); err != nil {
			return nil, "", err
		}
		if task == nil {
			if language = h.language; language == "" {
				if language, err = s.detect(); err != nil {
					return nil, "", err
				}
			}
			task = []int{s.r.Start, s.r.Languages[languageToken(language)], s.r.Tasks[taskTranscribe]}
		}
		prompt := task
		if old := before; len(old) > 0 {
			if !keep || w.apart {
				old = given
			}
			if len(old) > 0 {
				old = old[max(0, len(old)-(s.size/2-1)):]
				prompt = slices.Concat([]int{s.r.Before}, old, task)
			}
		}
		var k *take
		skip := false
		for _, temperature := range tries {
			if k, err = s.try(ctx, prompt, len(prompt)-len(task), temperature, h.random); err != nil {
				return nil, "", err
			}
			if skip = k.sure < leastSure && k.silent > mostSilent; skip || k.sure >= leastSure && k.repeats <= mostRepeats {
				break
			}
		}
		keep = k.temperature < 0.5
		ids := k.ids
		if ids[len(ids)-1] == s.r.End {
			ids = ids[:len(ids)-1]
		}
		words := 0
		for _, id := range ids {
			if id < s.r.End {
				words++
			}
		}
		// Speech has three tokens a second or more. What a quiet window has less of isn't said there.
		if skip || len(ids) == 0 || w.quiet && float64(words) < w.seconds {
			at += n
			continue
		}
		some, on := split(ids, first, n)
		for _, g := range some {
			g.start += float64(at) * timeStep / timeFrames
			g.end += float64(at) * timeStep / timeFrames
			g.take, g.at = k, at
			// Nothing is said after the end.
			length := float64(len(sound)) / soundRate
			if g.start >= length {
				continue
			}
			g.end = min(g.end, length)
			all = append(all, g)
			old := g.ids
			if len(old) > 2 && old[len(old)-2] >= first { // it ends with two times
				old = old[:len(old)-1]
			}
			before = append(before[:len(before):len(before)], old...)
		}
		at += on
	}
	return all, language, nil
}

// split cuts a window's tokens at every two times in a row, and tells how many of its frames they are for.
func split(ids []int, first, frames int) (all []segment, on int) {
	when := func(i int) float64 { return float64(ids[i]-first) * timeStep }
	isTime := func(i int) bool { return i >= 0 && ids[i] >= first }
	last := len(ids) - 1
	from := 0
	for i := 1; i <= last; i++ {
		if isTime(i-1) && isTime(i) {
			all = append(all, segment{start: when(from), end: when(i - 1), ids: ids[from:i]})
			from = i
		}
	}
	switch alone := isTime(last) && !isTime(last-1) && last > 0; {
	case len(all) == 0:
		end := float64(frames/timeFrames) * timeStep
		for i := last; i >= 0; i-- {
			if isTime(i) {
				if ids[i] != first {
					end = when(i)
				}
				break
			}
		}
		return []segment{{end: end, ids: ids}}, frames
	case alone: // nobody speaks after it
		return append(all, segment{start: when(from), end: when(last), ids: ids[from:]}), frames
	}
	// What follows the last pair is cut off, and is for the next window. The pair's second time stays with the text before.
	g := &all[len(all)-1]
	g.ids = ids[from-len(g.ids) : from+1]
	if on = (ids[from-1] - first) * timeFrames; on <= 0 {
		on = frames
	}
	return all, on
}

func languageToken(language string) string { return "<|" + language + "|>" }

// detect gives the language that the window sounds most like.
func (s *transcriber) detect() (string, error) {
	logits, err := s.model.read([]int{s.r.Start}, 0)
	if err != nil {
		return "", err
	}
	best := ""
	for name, id := range s.r.Languages {
		if old := s.r.Languages[best]; best == "" || logits[id] > logits[old] || logits[id] == logits[old] && id < old {
			best = name
		}
	}
	return strings.Trim(best, "<|>"), nil
}

// try writes the text of the window after a prompt, whose task starts at start.
func (s *transcriber) try(ctx context.Context, prompt []int, start int, temperature float64, random *rand.Rand) (*take, error) {
	k := &take{temperature: temperature}
	logits, err := s.model.read(prompt[:start+1], 0)
	if err != nil {
		return nil, err
	}
	odds := slices.Clone(logits)
	softmax(odds)
	k.silent = float64(odds[s.r.NoTimes-1])
	if logits, err = s.model.read(prompt[start+1:], start+1); err != nil {
		return nil, err
	}
	most := min(s.r.Most+min(s.size/2-1, len(prompt)), s.size) - len(prompt)
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		copy(odds, logits)
		total := s.allow(odds, k.ids)
		if temperature > 0 {
			total = fewest(odds, leastOdds)
		}
		id := chance(odds, temperature, random)
		if !(odds[id] > 0) {
			return nil, fmt.Errorf("no token can be picked")
		}
		k.sure += math.Log(float64(odds[id]) / total)
		k.ids = append(k.ids, id)
		if id == s.r.End || len(k.ids) == most {
			break
		}
		if logits, err = s.model.read([]int{id}, len(prompt)+len(k.ids)-1); err != nil {
			return nil, err
		}
	}
	k.sure /= float64(len(k.ids))
	k.repeats = packed(k.ids, len(odds))
	return k, nil
}

// allow turns the logits for the token after ids into odds, with none for what can't come there, and gives their sum.
func (s *transcriber) allow(x []float32, ids []int) (total float64) {
	none := func(x []float32) {
		for i := range x {
			x[i] = float32(math.Inf(-1))
		}
	}
	first := s.r.NoTimes + 1
	for _, id := range s.r.Suppress {
		none(x[id:][:1])
	}
	none(x[s.r.NoTimes:first])
	n := len(ids)
	if n == 0 { // a time comes first, and not a late one
		for _, id := range s.r.SuppressFirst {
			none(x[id:][:1])
		}
		none(x[:first])
		if s.r.FirstTime != nil {
			none(x[min(len(x), first+*s.r.FirstTime+1):])
		}
	} else {
		// Times come in pairs, but for the first and the last.
		one := ids[n-1] >= first
		two := n < 2 || ids[n-2] >= first
		if one && two {
			none(x[first:])
		} else if one {
			none(x[:s.r.End])
		}
		// And they don't go back. Only the second of a pair may be the same.
		for i := n - 1; i >= 0; i-- {
			if ids[i] >= first {
				low := ids[i] + 1
				if one { // after two there is none at all
					low--
				}
				none(x[first:low])
				break
			}
		}
	}
	softmax(x)
	// If a time, any time, is likelier than every word, it is a time.
	for _, v := range x[first:] {
		total += float64(v)
	}
	if total > float64(slices.Max(x[:first])) {
		clear(x[:first])
		return total
	}
	return 1
}

// fewest leaves only the n best odds, and those as good as the last of them. It gives their sum.
func fewest(x []float32, n int) (total float64) {
	if n < len(x) {
		best := slices.Clone(x)
		slices.SortFunc(best, func(a, b float32) int { return cmp.Compare(b, a) })
		for i, v := range x {
			if v < best[n-1] {
				x[i] = 0
			}
		}
	}
	for _, v := range x {
		total += float64(v)
	}
	return total
}

// chance picks by odds, made even by the temperature. At 0 it takes the best.
func chance(x []float32, temperature float64, random *rand.Rand) int {
	best := argmax(x)
	if temperature == 0 {
		return best
	}
	weigh := func(v float32) float64 {
		if v == 0 {
			return 0
		}
		return math.Exp(math.Log(float64(v)/float64(x[best])) / temperature)
	}
	sum := 0.0
	for _, v := range x {
		sum += weigh(v)
	}
	at := random.Float64() * sum
	for i, v := range x {
		if v := weigh(v); v > 0 {
			if at -= v; at < 0 {
				return i
			}
		}
	}
	return best
}

// packed is how many times shorter the tokens get when they are compressed.
func packed(ids []int, vocab int) float64 {
	each := int(math.Log2(float64(vocab))/8) + 1
	var raw, small bytes.Buffer
	for _, id := range ids {
		for i := range each {
			raw.WriteByte(byte(id >> (8 * i)))
		}
	}
	w := zlib.NewWriter(&small)
	w.Write(raw.Bytes())
	w.Close()
	return float64(raw.Len()) / float64(small.Len())
}

// text gives what the tokens say, without the times.
func (s *transcriber) text(all ...segment) string {
	var b strings.Builder
	for _, g := range all {
		for _, id := range g.ids {
			if id < s.r.End {
				b.WriteString(s.t.piece(id))
			}
		}
	}
	return strings.TrimSpace(strings.ToValidUTF8(b.String(), "\ufffd"))
}
