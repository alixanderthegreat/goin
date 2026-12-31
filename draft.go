package main

import (
	"errors"
	"math/bits"
	"slices"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// checker is an engine that can take a token with guesses of those after it, all in one pass, and then take back the
// wrong ones. What it says and holds afterwards is, bit for bit, what steps would have left.
type checker interface {
	guess(id, most int) (fork, error)          // what may come after id, which is next
	check(f fork) (n int, err error)           // takes the first n of f, at least one
	after(i int) (logits []float32, err error) // those after the i-th of them
	keep(rows []int) error                     // takes back all but these, which are a path from the first
}

// fork is tokens that may come next, in one line or more. The first is what the others all follow.
type fork struct {
	ids []int
	on  []int // which of ids each comes right after, always one before it, but for the first; nil if each follows the last
}

// next gives which of f is id right after the i-th, or 0.
func (f *fork) next(i, id int) int {
	for j := i + 1; j < len(f.ids); j++ {
		if f.on == nil {
			return btoi(f.ids[j] == id) * j
		}
		if f.on[j] == i && f.ids[j] == id {
			return j
		}
	}
	return 0
}

// cut leaves the first n.
func (f *fork) cut(n int) {
	if f.ids = f.ids[:n]; f.on != nil {
		f.on = f.on[:n]
	}
}

// ranker is a checker that knows the likeliest tokens after the i-th that it took, without passing on all the logits.
type ranker interface {
	best(i int) []scored // at least the mostRanked likeliest, those first, or nil if it can't tell
}

const mostRanked = 64 // as many as Muse Glimmer is sampled from

// undo is what a card needs to take back a sequence's last tokens: all that they write over, from before them, and what
// they put into it.
type undo struct {
	kept   cuda.Buf // a copy of the sequence's
	layers []redo
	ple    cuda.Buf
	mtp    cuda.Buf // the guesser's index keys
	tails  cuda.Buf // the streams after every token
	logits cuda.Buf // a row a token
}

// redo is what a pass's rows put into a layer's state.
type redo struct{ mixed, lk, rates, iqk cuda.Buf }

func (g *gpu) newUndo(rows int) (*undo, error) {
	c, u := g.c, &undo{}
	keys, values := c.LinKeyHeads*c.LinKeyDim, c.LinValueHeads*c.LinValueDim
	u.kept = g.alloc(g.keeps())
	for _, l := range g.layers {
		var r redo
		if l.lin != nil {
			r = redo{mixed: g.alloc(rows * (2*keys + values)), lk: g.alloc(rows * keys), rates: g.alloc(2 * rows * c.LinValueHeads)}
		} else {
			r.iqk = g.alloc(rows * (c.IndexHeads + 1) * c.IndexDim)
		}
		u.layers = append(u.layers, r)
	}
	if g.ple != nil {
		u.ple = g.alloc(rows * c.Streams * c.Hidden)
	}
	if g.to == c.Layers {
		u.logits = g.alloc(rows * c.Vocab)
	}
	if g.mtp != nil {
		u.mtp, u.tails = g.alloc(rows*(c.IndexHeads+1)*c.IndexDim), g.alloc(rows*c.Streams*c.Hidden)
	}
	return u, g.err
}

// check is run, with a step's bits, the logits after every row, and a way back.
func (b *batch) check(u *undo, ids []int, in, out []float32) error {
	b.gpu.s.Copy(u.kept, b.all, b.keeps())
	was := redo{b.mixed, b.lk, b.rates, b.iqk}
	b.undo = u
	defer func() {
		b.undo = nil
		b.mixed, b.lk, b.rates, b.iqk = was.mixed, was.lk, was.rates, was.iqk
	}()
	return b.run(ids, false, in, out, nil)
}

// keep goes back to before the last check's rows, and brings the state up to the end of the first n again. The keys,
// values and index blocks of the others may stay: they are by position, and whatever comes next writes over them.
func (b *batch) keep(u *undo, start, n int) error {
	c, s := b.c, b.gpu.s
	s.Copy(b.all, u.kept, b.keeps())
	b.pos, b.rows, b.start = start+n, n, start
	for i, l := range b.layers {
		r := u.layers[i]
		if l.lin != nil {
			b.convolve(l.lin, r.mixed)
			b.recall(l.lin, b.lq, r.lk, r.rates) // the queries matter only to what it recalls, which nobody reads
		} else {
			b.fill(l.attn, r.iqk)
		}
	}
	if b.ple != nil {
		s.Launch(b.k["q4_ple_conv_rows"], cuda.Over(c.Streams*c.Hidden, 256), u.ple, b.pleOut, b.ple.conv, b.ple.past, b.hyper,
			c.Streams*c.Hidden, c.PLEConv, c.NGram, start, n)
	}
	if p := b.mtp; p != nil {
		s.Copy(p.tail, u.tails+cuda.Buf(4*(n-1)*c.Streams*c.Hidden), c.Streams*c.Hidden)
		if b.start--; start == 0 { // it is a token behind
			b.start, b.rows = 0, n-1
		}
		b.fill(p.layer.attn, u.mtp)
	}
	return s.Err()
}

// drafts lets the sequences opened after it check up to rows tokens in one pass.
func (a *gpus) drafts(rows int) { a.checks = min(rows, a.rows, mostDrafts+1) }

func (q *seq) check(f fork) (n int, err error) {
	if f.on != nil {
		return 0, errors.New("this model checks one line only")
	}
	ids := f.ids
	at := q.at[0]
	most := min(len(ids), q.checks, q.holds()-at)
	for n = 1; n < most && ids[n] < q.parts[0].c.Vocab; n++ { // a guess isn't a picture's
	}
	if err := q.lay(ids[:n]); err != nil {
		return 0, err
	}
	q.stepped.Store(time.Now().UnixMilli())
	q.checked, q.before = append(q.checked[:0], ids[:n]...), append(q.before[:0], q.recent...)
	for i := range q.parts {
		var in, out []float32
		if i > 0 {
			in = q.streams[2*(i-1)]
		}
		if i+1 < len(q.parts) {
			out = q.streams[2*i]
		}
		if err := q.on(i, func(g *gpu) error { return g.small.check(q.own[i].undo, q.checked, in, out) }); err != nil {
			return 0, err
		}
	}
	return n, nil
}

func (q *seq) after(i int) ([]float32, error) {
	last := len(q.parts) - 1
	from := q.own[last].undo.logits + cuda.Buf(4*i*len(q.logits))
	return q.logits, q.parts[last].d.Do(func() error { return cuda.Download(q.logits, from) })
}

func (q *seq) keep(rows []int) error {
	n := len(rows)
	if n == len(q.checked) {
		return nil
	}
	start := q.at[0] - len(q.checked)
	copy(q.recent, q.before)
	for _, id := range q.checked[:n] {
		if len(q.recent) == 0 { // a plain model has no table
			break
		}
		copy(q.recent[1:], q.recent)
		q.recent[0] = q.parts[0].c.word(id)
	}
	return q.each(func(i int, g *gpu) error { return g.small.keep(q.own[i].undo, start, n) })
}

// copier guesses that what followed the last few tokens before will follow them again: a reply often repeats a name, a
// path or a piece of code from the conversation.
type copier struct {
	places []int32 // by the hash of copyMatch tokens, where they were followed by another
	seen   int     // how many tokens it knows the places of
}

const (
	mostChecked = 15 // guesses at once, as many as Muse Glimmer's drafter makes
	mostDrafts  = 9  // of Qwen4's, and of a copy
	mostOwn     = 5  // of the model's own guesses
	sureCopy    = 5  // a copy of this length is better than the model's guess
	copyMatch   = 3
	copyBits    = 17
)

func copyHash(ids []int) int {
	h := uint64(0)
	for _, id := range ids {
		h = bits.RotateLeft64(h, 21) ^ uint64(id)
	}
	return int(h * 0x9e3779b97f4a7c15 >> (64 - copyBits))
}

// copyLength is how many tokens to guess after so many that are the same. A wrong guess costs a fifth of a step, and the
// more is the same, the more likely the rest is: this did best in a replay of real conversations.
func copyLength(same int) int {
	switch {
	case same >= 10:
		return mostDrafts
	case same >= 6:
		return 5
	case same >= 4:
		return 3
	}
	return 2
}

// next guesses up to n tokens after ids. Between calls ids may lose its end, and grow.
func (c *copier) next(ids []int, n int) (guess []int) {
	if len(ids) <= copyMatch {
		return nil
	}
	if c.places == nil {
		c.places = make([]int32, 1<<copyBits)
	}
	for at := max(copyMatch, min(c.seen, len(ids))); at < len(ids); at++ {
		c.places[copyHash(ids[at-copyMatch:at])] = int32(at)
	}
	c.seen = len(ids)
	end := ids[len(ids)-copyMatch:]
	at := int(c.places[copyHash(end)])
	if at < copyMatch || at >= len(ids) || !slices.Equal(ids[at-copyMatch:at], end) {
		return nil
	}
	same := copyMatch
	for same < 10 && same < at && ids[at-1-same] == ids[len(ids)-1-same] {
		same++
	}
	for i := range min(n, copyLength(same)) {
		if at+i < len(ids) {
			guess = append(guess, ids[at+i])
		} else { // what it copies runs into the guess: a repetition
			guess = append(guess, guess[at+i-len(ids)])
		}
	}
	return guess
}
