package main

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"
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
	paces  paces
	tower  seer  // on the first card, or nil
	ears   *ears // there too, or nil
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
	row     []float32   // a token's streams on their way from one card to the next
	streams [][]float32 // and a batch's: two buffers for every card
	logits  []float32
	state   []float32 // what the model made of the last token, before its logits, or nil if nobody wants it
	checked []int     // the last check's tokens
	before  []int     // and recent before them
	pageTable
	pace
}

// gpuSeq is what a card holds of a sequence, but for the keys and values.
type gpuSeq struct {
	all    cuda.Buf   // what gpu.kept lists
	blocks []cuda.Buf // the index blocks of each layer that has them, and of the guesser
	undo   *undo      // nil if it does no checks
	batch  *batch     // for its prompts, or nil
}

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
		pageTable: newPageTable(a.parts[0].size, len(a.parts)), row: make([]float32, c.Streams*c.Hidden), logits: make([]float32, c.Vocab)}
	if a.rows > 0 {
		q.streams = make([][]float32, 2*len(a.parts))
		for i := range q.streams {
			q.streams[i] = make([]float32, a.rows*len(q.row))
		}
	}
	for i, g := range a.parts {
		err := g.d.Do(func() (err error) {
			q.copies[i].at = g.alloc(len(q.table))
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
	a.seqs, a.paces = append(a.seqs, q), append(a.paces, &q.pace)
	return q, q.reset()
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
	if have := q.holds(); n > have-q.at[0] {
		return fmt.Errorf("no room for more than %d tokens", have)
	}
	return nil
}

// show gives the sequence the pictures that the tokens it is fed next may be of.
func (q *seq) show(p pictures) { q.seen = p }

// look has the tower see the pictures among ids, if it hasn't yet.
func (q *seq) look(ctx context.Context, ids []int) error {
	return q.seen.look(ctx, ids, func(p *picture) error {
		on := func(f func() error) error { return q.on(0, func(*gpu) error { return f() }) }
		if p.sound != nil {
			if q.ears == nil {
				return errors.New("nothing here can hear a sound")
			}
			return q.ears.hear(p, on)
		}
		if q.tower == nil {
			return errors.New("nothing here can see a picture")
		}
		return q.tower.see(p, on)
	})
}

// listen gives the next second of a live sound as a picture whose vectors are known.
func (q *seq) listen(h *hearing, second []float32) (*picture, error) {
	if q.ears == nil || q.ears.live == nil {
		return nil, errors.New("nothing here can hear a live sound")
	}
	return q.ears.listen(h, second, func(f func() error) error { return q.on(0, func(*gpu) error { return f() }) })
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

// mind makes the sequence keep what the model makes of every token, or no longer, and minds gives the last one's.
func (q *seq) mind(on bool) {
	q.state = nil
	if on {
		q.state = make([]float32, q.parts[0].c.Hidden)
	}
}

func (q *seq) minds() []float32 { return q.state }

// see lets the sequences take pictures, of up to so many pixels.
func (a *gpus) see(pixels int) error {
	g := a.parts[0]
	return g.d.Do(func() error {
		t, err := g.newTower(g.m.vision, pixels)
		if err == nil {
			a.tower = t
		}
		return err
	})
}

// seer sets a picture's vectors. It uses the card only within on.
type seer interface {
	see(p *picture, on func(func() error) error) error
}

// sense lets the sequences take sounds and, if pictures is set, those, as far as the checkpoint in dir has what it takes.
func (a *gpus) sense(dir string, pictures bool) (sees, hears bool, err error) {
	g := a.parts[0]
	if a.ears, err = loadEars(dir, &g.board, g.c.Hidden); err != nil || !pictures {
		return false, a.ears != nil, err
	}
	e, err := loadOmniEyes(dir, &g.board, g.c.Hidden, g.m.embed.row)
	if e != nil {
		a.tower = e
	}
	return e != nil, a.ears != nil, err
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

// passes runs ids in batches.
func (q *seq) passes(ctx context.Context, ids []int, want bool) (taken int, err error) {
	defer q.left.Store(0)
	// The n-gram table is mostly on the disk, and a card would wait for it. So the system hears early what comes next.
	const early = 4 // batches
	var all sync.WaitGroup
	defer all.Wait()
	expect := func(n int) {}
	if table := q.parts[0].m.ple; table != nil {
		words, told := table.after(q.recent, ids), 0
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
	p := pipe{len(q.parts), q.streams, func(taken int) int {
		q.left.Store(int64(len(ids) - taken))
		expect(taken + early*q.rows)
		return q.paces.most(&q.pace, q.rows)
	}, q.run}
	return p.feed(ctx, ids, want)
}
