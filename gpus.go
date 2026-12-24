package main

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// gpus is a model on one or more cards, each with its own run of layers. Its sequences run at the same time: while one
// is on a card, another can be on the next.
type gpus struct {
	parts  []*gpu
	rows   int // the most tokens in a batch, or 0
	checks int // and in a check
	seqs   []*seq
	tower  *tower // on the first card, or nil
}

// seq is a sequence on the cards. It shares nothing with the others but the weights and the pool that its keys and
// values are in. Its methods must be called one at a time.
type seq struct {
	*gpus
	at      []int // where each card is in it: they differ while batches are under way
	own     []gpuSeq
	recent  []int       // the n-gram table's tokens
	seen    pictures    // what the tokens to come may be of
	spots   []spot      // its tokens'
	table   []int32     // the page of the pool that each pageTokens tokens are in
	pages   int         // how many of the table are set
	row     []float32   // a token's streams on their way from one card to the next
	streams [][]float32 // and a batch's: two buffers for every card
	logits  []float32
	checked []int        // the last check's tokens
	before  []int        // and recent before them
	stepped atomic.Int64 // when it last took a token alone, in Unix milliseconds
	left    atomic.Int64 // how many tokens of a prompt it still has to read
}

// gpuSeq is what a card holds of a sequence, but for the keys and values.
type gpuSeq struct {
	table  cuda.Buf
	placed int        // how much of the table is on the card
	all    cuda.Buf   // what gpu.kept lists
	blocks []cuda.Buf // the index blocks of each layer that has them, and of the guesser
	undo   *undo      // nil if it does no checks
	batch  *batch     // for its prompts, or nil
}

const pageTokens = 64 // of the kernels' key and value cache

func pagesOf(tokens int) int { return (tokens + pageTokens - 1) / pageTokens }

// newGPUs copies m to the cards, layers[i] of its layers to cards[i]. A sequence can have size tokens, and all of them
// pool. m must not be stepped while they are in use.
func newGPUs(m *model, cards, layers []int, size, pool int, exact bool) (*gpus, error) {
	if err := fits(m.c); err != nil {
		return nil, err
	}
	sum := 0
	for _, n := range layers {
		if n < 1 {
			return nil, errors.New("every card needs a layer")
		}
		sum += n
	}
	if len(cards) != len(layers) || sum != m.c.Layers {
		return nil, fmt.Errorf("%d layers on %d cards, the model has %d", sum, len(cards), m.c.Layers)
	}
	all := &gpus{}
	from := 0
	for i, card := range cards {
		g, err := newGPU(m, card, from, from+layers[i], size, pool, exact)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("card %d: %w", card, err), all.close())
		}
		all.parts, from = append(all.parts, g), from+layers[i]
	}
	return all, nil
}

func (a *gpus) close() (err error) {
	for _, g := range a.parts {
		err = errors.Join(err, g.d.Close())
	}
	return err
}

// open makes a sequence. It has no pages of the pool yet.
func (a *gpus) open() (*seq, error) {
	c := a.parts[0].c
	q := &seq{gpus: a, at: make([]int, len(a.parts)), own: make([]gpuSeq, len(a.parts)), recent: make([]int, c.NGram),
		table: make([]int32, a.parts[0].size/pageTokens), row: make([]float32, c.Streams*c.Hidden), logits: make([]float32, c.Vocab)}
	if a.rows > 0 {
		q.streams = make([][]float32, 2*len(a.parts))
		for i := range q.streams {
			q.streams[i] = make([]float32, a.rows*len(q.row))
		}
	}
	for i, g := range a.parts {
		err := g.d.Do(func() (err error) {
			if q.own[i], err = g.newSeq(); err == nil && a.checks > 1 {
				q.own[i].undo, err = g.newUndo(a.checks)
			}
			if err == nil && g.batch != nil {
				q.own[i].batch, err = g.batch.own(a.rows, g.batch.fast)
			}
			return err
		})
		if err != nil {
			return nil, err
		}
	}
	a.seqs = append(a.seqs, q)
	return q, q.reset()
}

// place gives the sequence pages of the pool from the page at on, and takes those it had there.
func (q *seq) place(at int, pages []int32) {
	q.pages = at + copy(q.table[at:], pages)
	for i := range q.own {
		q.own[i].placed = min(q.own[i].placed, at)
	}
}

// placeAll is for a sequence that has the pool to itself.
func (q *seq) placeAll() {
	pages := make([]int32, len(q.table))
	for i := range pages {
		pages[i] = int32(i)
	}
	q.place(0, pages)
}

// on runs f on a card, with the sequence in place there.
func (q *seq) on(i int, f func(g *gpu) error) error { return q.onFor(0, i, f) }

// onFor is on for so much work: 0 for what takes only a moment.
func (q *seq) onFor(work, i int, f func(g *gpu) error) error {
	g := q.parts[i]
	g.line.lock(work)
	defer g.line.unlock()
	return g.d.Do(func() error {
		if err := g.use(q, i); err != nil {
			return err
		}
		defer func() { q.at[i] = g.pos }()
		return f(g)
	})
}

// run runs a batch on a card. A reply or a shorter prompt that waits for the card meanwhile has it between two layers: a
// layer takes milliseconds, and all of them so long that a reply would crawl. A longer prompt has to wait for the batch.
func (q *seq) run(i int, ids []int, want bool, in, out []float32) error {
	left := int(q.left.Load())
	return q.onFor(left, i, func(g *gpu) error {
		return q.own[i].batch.run(ids, want, in, out, func() error {
			if g.line.yield(left) {
				return g.use(q, i)
			}
			return nil
		})
	})
}

// each runs f for every card at once.
func (q *seq) each(f func(i int, g *gpu) error) error {
	errs := make([]error, len(q.parts))
	var all sync.WaitGroup
	for i := range q.parts {
		all.Go(func() { errs[i] = q.on(i, func(g *gpu) error { return f(i, g) }) })
	}
	all.Wait()
	return errors.Join(errs...)
}

// reset forgets the sequence's tokens.
func (q *seq) reset() error { return q.each(func(_ int, g *gpu) error { return g.reset() }) }

// save gives a mark to go back to here with.
func (q *seq) save() (*mark, error) {
	k := &mark{pos: q.at[0], recent: slices.Clone(q.recent), state: make([][][]float32, len(q.parts))}
	err := q.each(func(i int, g *gpu) (err error) {
		k.state[i], err = g.save()
		return err
	})
	if err != nil {
		return nil, err
	}
	return k, nil
}

// restore goes back to where k was saved. The tokens before there must still be the ones that were.
func (q *seq) restore(k *mark) error {
	copy(q.recent, k.recent)
	return q.each(func(i int, g *gpu) error { return g.restore(k.pos, k.state[i]) })
}

// room is an error if the sequence can't take n more tokens.
func (q *seq) room(n int) error {
	if have := min(q.pages*pageTokens, q.parts[0].size); n > have-q.at[0] {
		return fmt.Errorf("no room for more than %d tokens", have)
	}
	return nil
}

// show gives the sequence the pictures that the tokens it is fed next may be of.
func (q *seq) show(p pictures) { q.seen = p }

// look has the tower see the pictures among ids, if it hasn't yet.
func (q *seq) look(ctx context.Context, ids []int) error {
	for _, id := range ids {
		p, _ := q.seen.of(id)
		if p == nil || p.vectors != nil {
			continue
		}
		if q.tower == nil {
			return errors.New("nothing here can see a picture")
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		err := q.tower.see(p, func(f func() error) error { return q.on(0, func(*gpu) error { return f() }) })
		if err != nil {
			return err
		}
	}
	return nil
}

// lay finds the spots of the next tokens.
func (q *seq) lay(ids []int) error {
	if err := q.room(len(ids)); err != nil {
		return err
	}
	at, last := q.at[0], noSpot
	if at > 0 {
		last = q.spots[at-1]
	}
	q.spots = q.spots[:at]
	for _, id := range ids {
		var err error
		if last, err = q.seen.next(last, id, q.parts[0].c); err != nil {
			return err
		}
		q.spots = append(q.spots, last)
	}
	return nil
}

// step feeds one token. It gives the next token's logits if asked to, in a slice the next step reuses.
func (q *seq) step(id int, want bool) ([]float32, error) {
	if err := q.lay([]int{id}); err != nil {
		return nil, err
	}
	q.stepped.Store(time.Now().UnixMilli())
	for i := range q.parts {
		if err := q.on(i, func(g *gpu) error { return g.step(id, want, q.row) }); err != nil {
			return nil, err
		}
	}
	if !want {
		return nil, nil
	}
	return q.logits, nil
}

// see lets the sequences take pictures, of up to so many pixels.
func (a *gpus) see(pixels int) error {
	g := a.parts[0]
	return g.d.Do(func() (err error) {
		a.tower, err = g.newTower(g.m.vision, pixels)
		return err
	})
}

// batches makes prompts run up to rows tokens at a time, on the tensor cores if fast is set and the cards have them.
// It is for the sequences opened after it.
func (a *gpus) batches(rows int, fast bool) error {
	for _, g := range a.parts {
		if g.exact {
			return errors.New("batches need quantized activations")
		}
		err := g.d.Do(func() (err error) {
			if fast {
				more, err := g.d.TensorCores()
				if err == nil {
					maps.Copy(g.k, more)
				}
				fast = err == nil
			}
			if g.batch, err = g.newBatch(rows, fast); err != nil {
				return err
			}
			g.small, err = g.batch.own(min(rows, mostDrafts+1), false)
			return err
		})
		if err != nil {
			return err
		}
	}
	a.rows = rows
	return nil
}

// feed takes many tokens, and gives the logits after the last if asked to. When ctx ends it stops at the next batch,
// with its error. n is how many tokens were taken; after any other error it isn't known what the cards hold.
func (q *seq) feed(ctx context.Context, ids []int, want bool) (logits []float32, n int, err error) {
	if err := q.look(ctx, ids); err != nil {
		return nil, 0, err
	}
	if err := q.lay(ids); err != nil {
		return nil, 0, err
	}
	if q.streams != nil && len(ids) > 1 {
		if n, err = q.passes(ctx, ids, want); err != nil || !want {
			return nil, n, err
		}
		return q.logits, n, nil
	}
	for i, id := range ids {
		if err := ctx.Err(); err != nil {
			return nil, i, err
		}
		if logits, err = q.step(id, want && i == len(ids)-1); err != nil {
			return nil, i, err
		}
	}
	return logits, len(ids), nil
}

// besideRows is how many tokens a batch may have while another sequence makes a reply or reads a shorter prompt, which
// waits for one of its layers each time it needs a card. With more the reply loses more than the prompt gains.
var besideRows = 256

// most is how many tokens the next batch may have.
func (q *seq) most() int {
	for _, x := range q.seqs {
		if x == q {
			continue
		}
		left := x.left.Load()
		if shorter := left > 0 && left < q.left.Load(); shorter || time.Now().UnixMilli()-x.stepped.Load() < 1000 {
			return min(q.rows, besideRows)
		}
	}
	return q.rows
}

// passes runs ids in batches, every card on its own: while one is at a batch, the card before is at the next.
// Only the first card heeds ctx: the others finish what it began, so all end at the same token.
func (q *seq) passes(ctx context.Context, ids []int, want bool) (taken int, err error) {
	type pass struct {
		ids     []int
		want    bool
		streams []float32
	}
	defer q.left.Store(0)
	errs := make([]error, len(q.parts))
	stop := make(chan struct{}) // closed at the first error
	var once sync.Once
	var all sync.WaitGroup
	var in, back chan pass // from the card before, and its buffers back to it
	// The n-gram table is mostly on the disk, and a card would wait for it. So the system hears early what comes next.
	const early = 4 // batches
	table := q.parts[0].m.ple
	var words []int
	told := 0
	expect := func(n int) {}
	if table != nil {
		words = table.after(q.recent, ids)
		expect = func(n int) {
			if first, to := told, min(n, len(ids)); first < to {
				told = to
				before := len(words) - len(ids)
				all.Go(func() {
					table.expect(words[:before+to], before+first, func() bool { return ctx.Err() != nil })
				})
			}
		}
	}
	for i := range q.parts {
		var out, free chan pass
		if i+1 < len(q.parts) {
			out, free = make(chan pass, 2), make(chan pass, 2)
			for j := range 2 {
				free <- pass{streams: q.streams[i*2+j]}
			}
		}
		from, done := in, back
		all.Go(func() {
			if out != nil {
				defer close(out)
			}
			for {
				var x, y pass
				if from != nil {
					var more bool
					select {
					case x, more = <-from:
					case <-stop:
					}
					if !more {
						return
					}
				} else {
					if taken == len(ids) || ctx.Err() != nil {
						return
					}
					q.left.Store(int64(len(ids) - taken))
					x.ids = ids[taken:min(taken+q.most(), len(ids))]
					x.want = want && taken+len(x.ids) == len(ids)
					expect(taken + early*q.rows)
				}
				if free != nil {
					select {
					case y = <-free:
					case <-stop:
						return
					}
				}
				err := q.run(i, x.ids, x.want, x.streams, y.streams)
				if err != nil {
					errs[i] = err
					once.Do(func() { close(stop) })
					return
				}
				if done != nil {
					done <- x
				} else {
					taken += len(x.ids)
				}
				if out != nil {
					y.ids, y.want = x.ids, x.want
					out <- y
				}
			}
		})
		in, back = out, free
	}
	all.Wait()
	if err := errors.Join(errs...); err != nil {
		return taken, err
	}
	if taken < len(ids) {
		return taken, ctx.Err()
	}
	return taken, nil
}
