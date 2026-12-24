package main

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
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

// gpu is one card's part. It takes the weights of a loaded model, and its n-gram table, which stays on the
// host; it uses none of that model's own state but the last few tokens the table is looked up by.
//
// The kernels multiply int4 weights by a vector quantized to int8 with one scale. When exact is set they take
// the vector as it is: slower, but close enough to the reference to test everything else against it. Then the cache
// of keys and values is f32 too, and not f16.
type gpu struct {
	m     *model
	c     *config
	d     *cuda.Device
	s     *cuda.Stream
	k     map[string]cuda.Func
	exact bool
	err   error // the first failed allocation or upload

	from, to int // its layers
	size     int // tokens it has room for in a sequence
	pool     int // and in all of them
	row      []float32

	// The sequence it is at, which use sets.
	line   line
	pos    int
	table  cuda.Buf
	all    cuda.Buf
	answer []float32
	seen   pictures
	spots  []spot

	layers []gpuLayer
	mixer  gpuHyper
	head   gpuMat
	ple    *gpuPLE
	mtp    *gpuMTP

	x, normed, low, up, inject, in, out, last cuda.Buf // named as in model
	logits                                    cuda.Buf
	input, linOut, attnOut                    gpuVec

	mixed, convolved, z, a, b, rates, lq, lk, recalled cuda.Buf

	qg, q, gate, key, value, context                           cuda.Buf
	iqk, iq, scores, chosen, entries, masks, entryCount, parts cuda.Buf
	freq, indexFreq                                            cuda.Buf
	turns                                                      cuda.Buf // the spots of the tokens under way

	routed, noBias, picks, shares             cuda.Buf
	pairs, gates, gateScales, gateWork        cuda.Buf
	sharedPair, sharedGateWork, sharedOut, sh cuda.Buf
	shared                                    gpuVec

	batch *batch // what the sequences' own are made of, or nil when it takes one token at a time
	small *batch // for the few rows of a check, which may run between two layers of a batch
}

// gpuMat is a matrix on the card: int4 codes with an f16 scale for every 32, or f32.
type gpuMat struct {
	rows, cols       int
	codes, scales, f cuda.Buf
}

// gpuVec is a matrix product's input: f32, and once quantized, int8 with one scale.
type gpuVec struct{ f, q, s cuda.Buf }

type gpuHyper struct {
	scale, inject cuda.Buf
	down, up      gpuMat
}

type gpuLayer struct {
	attnMix, moeMix        gpuHyper
	lin                    *gpuLinear
	attn                   *gpuAttention
	router, sharedIn       cuda.Buf
	pairs, down            gpuMat // every expert's gate and up rows, and its down rows
	sharedPair, sharedDown gpuMat
}

type gpuLinear struct {
	qkv, z, o                                  gpuMat
	a, b, conv, rate, bias, scale, past, state cuda.Buf
}

type gpuAttention struct {
	q, k, v, o                          gpuMat
	index, normQ, normK, normIQ, normIK cuda.Buf
	keys, values, blocks, filling       cuda.Buf
}

type gpuPLE struct {
	key, value, normKey, normQuery, normConv, conv, past cuda.Buf
	found, keys, queries, values, gated, normed          cuda.Buf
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

func newGPU(m *model, index, from, to, size, pool int, exact bool) (*gpu, error) {
	d, err := cuda.Open(index)
	if err != nil {
		return nil, err
	}
	g := &gpu{m: m, c: m.c, d: d, exact: exact, from: from, to: to, size: pagesOf(size) * pageTokens, pool: pagesOf(pool) * pageTokens}
	err = d.Do(func() error {
		var err error
		if g.k, err = d.Kernels(!exact); err != nil {
			return err
		}
		if g.s, err = d.NewStream(); err != nil {
			return err
		}
		g.upload()
		return g.err
	})
	if err != nil {
		return nil, errors.Join(err, d.Close())
	}
	return g, nil
}

// fits refuses the sizes the kernels don't take. They read weights in whole groups of 32.
func fits(c *config) error {
	for name, n := range map[string]int{
		"hidden_size": c.Hidden, "hc_lowrank": c.LowRank, "head_dim": c.HeadDim, "indexer_head_dim": c.IndexDim,
		"linear_value_head_dim": c.LinValueDim, "moe_intermediate_size": c.ExpertDim,
		"shared_expert_intermediate_size": c.SharedDim,
	} {
		if n%group != 0 {
			return fmt.Errorf("the GPU needs %s to be a multiple of %d, not %d", name, group, n)
		}
	}
	for _, rule := range []struct {
		ok   bool
		what string
	}{
		{c.HeadDim <= 256, "head_dim above 256"},
		{c.IndexHeads*c.IndexDim <= 1024, "an index query above 1024 values"},
		{c.Experts <= 512, "more than 512 experts"},
		{c.Active <= 16, "more than 16 active experts"},
		{c.Streams <= 32, "more than 32 streams"},
		{c.LinConv > 1, "linear_conv_kernel_dim of 1"},
	} {
		if !rule.ok {
			return errors.New("the GPU doesn't take " + rule.what)
		}
	}
	return nil
}

func (g *gpu) alloc(values int) cuda.Buf {
	if g.err != nil {
		return 0
	}
	b, err := g.d.Alloc(4 * values)
	g.err = err
	return b
}

func (g *gpu) floats(x []float32) cuda.Buf {
	b := g.alloc(len(x))
	if g.err == nil {
		g.err = cuda.Upload(b, x)
	}
	return b
}

// offsets uploads a norm's scales as the kernels want them: less the 1 that the loader added. Nothing is lost
// for a scale between 0.5 and 2.
func (g *gpu) offsets(x []float32) cuda.Buf {
	y := make([]float32, len(x))
	for i, v := range x {
		y[i] = v - 1
	}
	return g.floats(y)
}

func (g *gpu) plain(m *mat) cuda.Buf {
	x := make([]float32, m.rows*m.cols)
	par(m.rows, func(i int) { m.row(i, x[i*m.cols:][:m.cols]) })
	return g.floats(x)
}

func (g *gpu) vec(n int) gpuVec { return gpuVec{f: g.alloc(n), q: g.alloc(n/4 + 1), s: g.alloc(1)} }

// weight uploads matrices of the same width, one after the other, as int4. The kernels take a word of 8 codes
// with the first 4 in its bytes' low halves and the next 4 in the high ones.
func (g *gpu) weight(parts ...mat) gpuMat {
	w := gpuMat{cols: parts[0].cols}
	for _, p := range parts {
		w.rows += p.rows
	}
	groups := groupsOf(w.cols)
	w.codes, w.scales = g.alloc(w.rows*groups*4), g.alloc((w.rows*groups+1)/2)
	const batch = 4096
	at := 0
	for _, p := range parts {
		for first := 0; first < p.rows && g.err == nil; first += batch {
			n := min(batch, p.rows-first)
			codes, scales := make([]uint8, n*groups*16), make([]uint16, n*groups)
			par(n, func(i int) {
				packed := make([]byte, q4RowBytes(p.cols))
				if p.q4 != nil {
					copy(packed, p.q4[(first+i)*len(packed):])
				} else {
					x := make([]float32, p.cols)
					p.row(first+i, x)
					packQ4(packed, x)
				}
				for j := range groups {
					scales[i*groups+j] = toF16(math.Float32frombits(le32(packed[4*j:])))
					from, to := packed[4*groups+16*j:][:16], codes[(i*groups+j)*16:][:16]
					for k := range 16 { // weight k and weight k+16 share a byte of from
						for half := range 2 {
							at := k + 16*half
							to[at/8*4+at%4] |= from[k] >> (4 * half) & 15 << (at % 8 / 4 * 4)
						}
					}
				}
			})
			if g.err = cuda.Upload(w.codes+cuda.Buf(at*groups*16), codes); g.err == nil {
				g.err = cuda.Upload(w.scales+cuda.Buf(at*groups*2), scales)
			}
			at += n
		}
	}
	return w
}

func le32(b []byte) uint32 {
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
}

// toF16 rounds to the nearest half-precision number, a tie to the even one.
func toF16(x float32) uint16 {
	b := math.Float32bits(x)
	sign, a := uint16(b>>16&0x8000), math.Abs(float64(x))
	switch {
	case a >= 65520:
		return sign | 0x7c00
	case a < 1.0/(1<<14): // below the smallest normal number they are 2^-24 apart
		return sign | uint16(math.RoundToEven(a*(1<<24)))
	}
	exp := int(b>>23&255) - 127
	return sign | uint16(int(math.RoundToEven(math.Ldexp(a, 10-exp)))+(exp+14)<<10)
}

func (g *gpu) hyper(h *hyper) gpuHyper {
	y := gpuHyper{scale: g.offsets(h.scale), down: g.weight(h.down), up: g.weight(h.up)}
	if h.inject != nil {
		y.inject = g.plain(h.inject)
	}
	return y
}

// conv uploads a convolution's weights by channel, the oldest input's first.
func (g *gpu) conv(v *conv) cuda.Buf {
	size := len(v.w)
	x := make([]float32, size*len(v.w[0]))
	for age, w := range v.w {
		for i, y := range w {
			x[i*size+size-1-age] = y
		}
	}
	return g.floats(x)
}

func (g *gpu) layer(y *layer) gpuLayer {
	c := g.c
	cache := g.pool * c.KVHeads * c.HeadDim
	if !g.exact {
		cache /= 2 // f16
	}
	n := c.Experts
	var pairs []mat
	for e := range n {
		pairs = append(pairs, y.gate[e], y.up[e])
	}
	l := gpuLayer{
		attnMix: g.hyper(&y.attnMix), moeMix: g.hyper(&y.moeMix),
		router: g.plain(&y.router), sharedIn: g.plain(&y.sharedIn),
		pairs: g.weight(pairs...), down: g.weight(y.down[:n]...),
		sharedPair: g.weight(y.gate[n], y.up[n]), sharedDown: g.weight(y.down[n]),
	}
	if t := y.lin; t != nil {
		l.lin = &gpuLinear{
			qkv: g.weight(t.qkv), z: g.weight(t.z), o: g.weight(t.o), a: g.plain(&t.a), b: g.plain(&t.b),
			conv: g.conv(t.conv), rate: g.floats(t.rate), bias: g.floats(t.bias), scale: g.floats(t.scale),
		}
	} else {
		t := y.attn
		l.attn = &gpuAttention{
			q: g.weight(t.q), k: g.weight(t.k), v: g.weight(t.v), o: g.weight(t.o), index: g.plain(&t.index),
			normQ: g.offsets(t.normQ), normK: g.offsets(t.normK), normIQ: g.offsets(t.normIQ), normIK: g.offsets(t.normIK),
			keys: g.alloc(cache), values: g.alloc(cache),
		}
	}
	return l
}

func (g *gpu) upload() {
	m, c := g.m, g.c
	streams, heads := c.Streams*c.Hidden, c.Heads*c.HeadDim
	keys, values := c.LinKeyHeads*c.LinKeyDim, c.LinValueHeads*c.LinValueDim
	kv := c.KVHeads * c.HeadDim
	blocks := g.size/c.Block + 1
	for i := g.from; i < g.to; i++ {
		l := g.layer(&m.layers[i])
		g.layers = append(g.layers, l)
	}
	if g.to == c.Layers {
		g.mixer, g.head = g.hyper(&m.mixer), g.weight(m.head)
		if m.mtp != nil && !g.exact {
			g.mtp = g.newMTP(m.mtp)
		}
	}
	if p := m.ple; p != nil && c.PLELayers[0] > g.from && c.PLELayers[0] <= g.to {
		g.ple = &gpuPLE{
			key: g.plain(&p.key), value: g.plain(&p.value), normKey: g.offsets(p.normKey), normQuery: g.offsets(p.normQuery),
			normConv: g.offsets(p.normConv), conv: g.conv(p.conv),
			found: g.alloc(c.PLEDim), keys: g.alloc(streams), queries: g.alloc(streams), values: g.alloc(c.Hidden),
			gated: g.alloc(streams), normed: g.alloc(streams),
		}
	}

	g.row = make([]float32, c.Hidden)
	g.last, g.x, g.normed, g.up = g.alloc(c.Hidden), g.alloc(streams), g.alloc(streams), g.alloc(streams)
	g.low, g.inject, g.out, g.logits = g.alloc(c.LowRank), g.alloc(c.Streams), g.alloc(c.Hidden), g.alloc(c.Vocab)
	g.input, g.linOut, g.attnOut = g.vec(c.Hidden), g.vec(values), g.vec(heads)
	g.in, g.recalled, g.context = g.input.f, g.alloc(values), g.attnOut.f

	g.mixed, g.convolved = g.alloc(2*keys+values), g.alloc(2*keys+values)
	g.z, g.a, g.b, g.rates = g.alloc(values), g.alloc(c.LinValueHeads), g.alloc(c.LinValueHeads), g.alloc(2*c.LinValueHeads)
	g.lq, g.lk = g.alloc(keys), g.alloc(keys)

	g.qg, g.q, g.gate, g.key, g.value = g.alloc(2*heads), g.alloc(heads), g.alloc(heads), g.alloc(kv), g.alloc(kv)
	g.iqk, g.iq = g.alloc((c.IndexHeads+1)*c.IndexDim), g.alloc(c.IndexHeads*c.IndexDim)
	g.scores, g.chosen = g.alloc(blocks), g.alloc(blocks/32+1)
	g.entries, g.masks, g.entryCount = g.alloc(c.Budget/c.Block+1), g.alloc(c.Budget/c.Block+1), g.alloc(1)
	g.parts = g.alloc(maxSplits * (heads + 2*c.Heads))
	g.freq = g.floats(m.freq)
	wide := make([]float64, len(m.freq))
	for i := range wide {
		wide[i] = math.Pow(c.Rope.Theta, -float64(2*i)/float64(c.rotaryDim))
	}
	g.indexFreq, g.turns = g.alloc(2*len(wide)), g.alloc(turnsFor(c, 1))

	g.routed, g.noBias, g.picks, g.shares = g.alloc(c.Experts), g.floats(make([]float32, c.Experts)), g.alloc(c.Active), g.alloc(c.Active)
	g.pairs, g.gates = g.alloc(c.Active*2*c.ExpertDim), g.alloc(c.Active*c.ExpertDim/4)
	g.gateScales, g.gateWork = g.alloc(c.Active), g.alloc(c.Active*c.ExpertDim)
	g.sharedPair, g.shared, g.sharedOut, g.sh = g.alloc(2*c.SharedDim), g.vec(c.SharedDim), g.alloc(c.Hidden), g.alloc(1)
	if g.err == nil {
		g.err = cuda.Upload(g.indexFreq, wide)
	}
}

// newSeq makes room for a sequence's own part.
func (g *gpu) newSeq() (gpuSeq, error) {
	c := g.c
	index := (g.size/c.Block + 1) * c.IndexDim
	own := gpuSeq{table: g.alloc(g.size / pageTokens), all: g.alloc(g.keeps())}
	for _, l := range g.layers {
		var blocks cuda.Buf
		if l.lin == nil {
			blocks = g.alloc(index)
		}
		own.blocks = append(own.blocks, blocks)
	}
	if g.mtp != nil {
		own.blocks = append(own.blocks, g.alloc(index))
	}
	return own, g.err
}

// use puts a sequence in place: what the card runs next is its.
func (g *gpu) use(q *seq, part int) error {
	own := &q.own[part]
	g.all = own.all
	g.kept() // sets the places
	for i := range g.layers {
		if t := g.layers[i].attn; t != nil {
			t.blocks = own.blocks[i]
		}
	}
	if g.mtp != nil {
		g.mtp.layer.attn.blocks = own.blocks[len(g.layers)]
	}
	if g.ple != nil {
		g.m.ple.recent = q.recent
	}
	g.table, g.pos, g.answer, g.seen, g.spots = own.table, q.at[part], q.logits, q.seen, q.spots
	if own.placed < q.pages {
		if err := cuda.Upload(g.table+cuda.Buf(4*own.placed), q.table[own.placed:q.pages]); err != nil {
			return err
		}
		own.placed = q.pages
	}
	return nil
}

// span is n 32-bit values on the card.
type span struct {
	at cuda.Buf
	n  int
}

// kept lists what every token writes over: with pos and the table's recent tokens, all that a sequence leaves
// on the card but the keys, values and index blocks. Those are by position, so cutting a sequence short leaves
// the ones before the cut as they were. All of it is in one piece, g.all, so that it can be copied at once.
func (g *gpu) kept() (list []span) {
	c, at := g.c, g.all
	keys, values := c.LinKeyHeads*c.LinKeyDim, c.LinValueHeads*c.LinValueDim
	add := func(place *cuda.Buf, n int) {
		*place = at
		list = append(list, span{at, n})
		at += cuda.Buf(4 * n)
	}
	for _, l := range g.layers {
		if l.lin != nil {
			add(&l.lin.past, (c.LinConv-1)*(2*keys+values))
			add(&l.lin.state, values*c.LinKeyDim)
		} else {
			add(&l.attn.filling, c.Block*c.IndexDim)
		}
	}
	if g.ple != nil {
		add(&g.ple.past, (c.PLEConv-1)*c.NGram*c.Streams*c.Hidden)
	}
	if p := g.mtp; p != nil {
		add(&p.layer.attn.filling, c.Block*c.IndexDim)
		add(&p.tail, c.Streams*c.Hidden)
	}
	return list
}

// keeps is how many values that is.
func (g *gpu) keeps() (n int) {
	for _, x := range g.kept() {
		n += x.n
	}
	return n
}

func (g *gpu) reset() error {
	for _, x := range g.kept() {
		g.s.Clear(x.at, x.n)
	}
	if g.ple != nil {
		for i := range g.m.ple.recent {
			g.m.ple.recent[i] = g.c.eos[0]
		}
	}
	g.pos = 0
	return g.s.Sync()
}

// save copies what the next token will write over to the host.
func (g *gpu) save() (all [][]float32, err error) {
	if err := g.s.Sync(); err != nil {
		return nil, err
	}
	for _, x := range g.kept() {
		values := make([]float32, x.n)
		if err := cuda.Download(values, x.at); err != nil {
			return nil, err
		}
		all = append(all, values)
	}
	return all, nil
}

func (g *gpu) restore(pos int, all [][]float32) error {
	if err := g.s.Sync(); err != nil {
		return err
	}
	for i, x := range g.kept() {
		if err := cuda.Upload(x.at, all[i]); err != nil {
			return err
		}
	}
	g.pos = pos
	return nil
}

// step runs the card's layers. The streams come from the card before and go to the one after through the host.
func (g *gpu) step(id int, want bool, streams []float32) error {
	c, s := g.c, g.s
	if g.from == 0 {
		g.m.vector(g.seen, id, g.row)
		s.Upload(g.last, g.row)
		s.Launch(g.k["q4_rep"], cuda.Over(len(streams), 256), g.last, g.x, c.Hidden, c.Streams)
	} else {
		s.Upload(g.x, streams)
	}
	turns, starts, err := g.turn(1)
	if err != nil {
		return err
	}
	for i := range g.layers {
		l := &g.layers[i]
		if g.ple != nil && c.PLELayers[0] == g.from+i+1 {
			g.m.ple.lookup([]int{id}, g.m.ple.found.f)
			g.addPLE()
		}
		g.block(l, turns, starts)
	}
	g.pos++
	if g.to < c.Layers {
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(streams, g.x)
	}
	if want {
		err = g.answerTo(&g.mixer, g.answer)
	} else {
		err = s.Sync()
	}
	if err == nil && g.mtp != nil && g.small != nil {
		err = g.small.follow([]int{id}, g.pos-1, g.x)
	}
	return err
}

// block runs one layer.
func (g *gpu) block(l *gpuLayer, turns [3]cuda.Buf, starts cuda.Buf) {
	g.mix(&l.attnMix)
	if l.lin != nil {
		g.linear(l.lin)
	} else {
		g.attention(l.attn, turns, starts)
	}
	g.addOut()
	g.mix(&l.moeMix)
	g.experts(l)
	g.addOut()
}

// answerTo gives the logits after the token whose streams are in x, of the first len(logits) tokens.
func (g *gpu) answerTo(h *gpuHyper, logits []float32) error {
	c, s := g.c, g.s
	g.mix(h)
	g.quantize(g.input, c.Hidden)
	head := g.head
	head.rows = len(logits)
	g.mul(&head, g.input, g.logits)
	if err := s.Sync(); err != nil {
		return err
	}
	return cuda.Download(logits, g.logits)
}

func (g *gpu) quantize(v gpuVec, n int) {
	if !g.exact {
		g.s.Launch(g.k["quant_vec"], cuda.Grid{X: 1, Block: 256, Shared: 256 * 4}, v.f, n, v.q, v.s)
	}
}

// mul sets y to w times a quantized x.
func (g *gpu) mul(w *gpuMat, x gpuVec, y cuda.Buf) {
	if g.exact {
		g.mulF(w, x.f, y)
		return
	}
	g.s.Launch(g.k["gemv_w4a8_fwd"], cuda.Grid{X: (w.rows + 7) / 8, Block: 256}, w.codes, x.q, w.scales, x.s, none, w.rows, w.cols/8, w.cols/32, y, 0)
}

// mulF sets y to w times an x that is still f32.
func (g *gpu) mulF(w *gpuMat, x, y cuda.Buf) {
	g.s.Launch(g.k["gemv_w4f32"], cuda.Grid{X: (w.rows + 7) / 8, Block: 256}, w.codes, x, w.scales, none, w.rows, w.cols/8, w.cols/32, y, 0)
}

// mulPlain sets y to an f32 matrix times x.
func (g *gpu) mulPlain(w cuda.Buf, rows, cols int, x, y cuda.Buf) {
	g.s.Launch(g.k["gemv_f32_f32"], cuda.Grid{X: rows, Block: 256, Shared: 256 * 4}, w, x, rows, cols, y)
}

const none = cuda.Buf(0)

// norms scales every stream of x to a root mean square of 1, and then by its scales.
func (g *gpu) norms(x, scale, y cuda.Buf) {
	g.s.Launch(g.k["q4_group_norm"], cuda.Grid{X: g.c.Streams, Block: 256, Shared: 256 * 8}, x, scale, y, g.c.Hidden, g.c.Eps)
}

func (g *gpu) mix(h *gpuHyper) {
	c, s, part := g.c, g.s, 1/float32(g.c.Streams)
	streams := c.Streams * c.Hidden
	g.norms(g.x, h.scale, g.normed)
	g.mulF(&h.down, g.normed, g.low)
	s.Launch(g.k["q4_hc_down_act"], cuda.Over(c.LowRank, 64), g.low, c.LowRank, part)
	g.mulF(&h.up, g.low, g.up)
	s.Launch(g.k["q4_hc_mix"], cuda.Over(c.Hidden, 64), g.up, g.normed, g.in, c.Hidden, c.Streams, part)
	if h.inject != 0 {
		g.mulPlain(h.inject, c.Streams, streams, g.normed, g.inject)
	}
}

func (g *gpu) addOut() {
	c := g.c
	g.s.Launch(g.k["q4_hc_inject"], cuda.Over(c.Streams*c.Hidden, 256), g.x, g.out, g.inject, c.Hidden, c.Streams, 1/float32(c.Streams))
}

func (g *gpu) linear(n *gpuLinear) {
	c, s := g.c, g.s
	kd, vd, heads := c.LinKeyDim, c.LinValueDim, c.LinValueHeads
	keys, values := c.LinKeyHeads*kd, heads*vd
	all := 2*keys + values
	g.quantize(g.input, c.Hidden)
	g.mul(&n.qkv, g.input, g.mixed)
	g.mul(&n.z, g.input, g.z)
	g.mulPlain(n.a, heads, c.Hidden, g.in, g.a)
	g.mulPlain(n.b, heads, c.Hidden, g.in, g.b)
	s.Launch(g.k["delta_conv"], cuda.Over(all, 256), g.mixed, n.conv, n.past, g.convolved, all, c.LinConv)
	s.Launch(g.k["delta_gates"], cuda.Over(heads, 64), g.b, g.a, n.bias, n.rate, g.rates, heads, float32(1))
	s.Launch(g.k["delta_norm"], cuda.Grid{X: c.LinKeyHeads, Block: 128, Shared: 2 * 128 * 4},
		g.convolved, g.lq, g.lk, c.LinKeyHeads, kd, keys, float32(1/math.Sqrt(float64(kd))))
	const rows = 32
	rule := "delta_rule_smem"
	if kd%4 == 0 {
		rule = "delta_rule_smem4"
	}
	s.Launch(g.k[rule], cuda.Grid{X: values / rows, Block: rows, Shared: (rows*(kd+1) + 2*kd) * 4},
		g.lq, g.lk, g.convolved, g.rates, n.state, g.recalled, heads, kd, vd, heads/c.LinKeyHeads, 2*keys)
	norm, shared := "delta_gnorm", 128*4
	if c.OutputGate == "sigmoid" {
		norm, shared = "q4_gnorm_sig", 128*8
	}
	s.Launch(g.k[norm], cuda.Grid{X: heads, Block: 128, Shared: shared}, g.recalled, g.z, n.scale, g.linOut.f, heads, vd, float32(c.Eps))
	g.quantize(g.linOut, values)
	g.mul(&n.o, g.linOut, g.out)
}

// maxSplits is how many pieces the kernels cut one attention's keys into at most.
const maxSplits = 32

// turnsFor is the values that turn sends for a batch of so many rows.
func turnsFor(c *config, rows int) int { return 3 * (rows + rows/c.Block + 1) }

// turn sends the spots of the next n tokens to the card: turns has all their times, then the rows and the columns, and
// starts the spot of every index block's first token, of the blocks that these tokens end. Nothing may be running.
func (g *gpu) turn(n int) (turns [3]cuda.Buf, starts cuda.Buf, err error) {
	return g.turnAt(g.turns, g.pos, n)
}

// turnAt sends those from the position pos on to a place of the caller's.
func (g *gpu) turnAt(to cuda.Buf, pos, n int) (turns [3]cuda.Buf, starts cuda.Buf, err error) {
	x := make([]int32, 0, turnsFor(g.c, n))
	for i := range turns {
		turns[i] = to + cuda.Buf(4*len(x))
		for _, s := range g.spots[pos:][:n] {
			x = append(x, s[i])
		}
	}
	first := pos / g.c.Block
	starts = to + cuda.Buf(4*len(x)) - cuda.Buf(12*first) // the kernel counts from the first block of all
	for b := first; b < (pos+n)/g.c.Block; b++ {
		x = append(x, g.spots[b*g.c.Block][:]...)
	}
	return turns, starts, cuda.Upload(to, x)
}

func (g *gpu) attention(t *gpuAttention, turns [3]cuda.Buf, starts cuda.Buf) {
	c, s, d, pos := g.c, g.s, g.c.HeadDim, g.pos
	heads, half := c.Heads*d, c.rotaryDim/2
	g.quantize(g.input, c.Hidden)
	g.mul(&t.q, g.input, g.qg)
	s.Launch(g.k["delta_qsplit"], cuda.Over(heads, 256), g.qg, g.q, g.gate, heads, d)
	g.mul(&t.k, g.input, g.key)
	g.mul(&t.v, g.input, g.value)
	s.Launch(g.k["qk_norm"], cuda.Grid{X: c.Heads + c.KVHeads, Block: 128, Shared: 128 * 8},
		g.q, g.key, t.normQ, t.normK, c.Heads, c.KVHeads, d, float32(c.Eps), 1)
	byRow, byCol := 3*c.Rope.Section[1], 3*c.Rope.Section[2]
	s.Launch(g.k["rope_kv_mrope_batched"], cuda.Over(c.Heads*half+c.KVHeads*(d-half), 256), g.q, g.key, g.value, g.freq, t.keys, t.values, g.table,
		c.Heads, c.KVHeads, d, pos, half, 1, float32(1), turns[0], turns[1], turns[2], byRow, byCol, 1)

	// The index: this token's query, its key's part in the block being filled, and the best blocks.
	n, wide := c.IndexDim, (c.IndexHeads+1)*c.IndexDim
	at := c.IndexHeads * n
	full, keep := (pos+1)/c.Block, c.Budget/c.Block
	g.mulPlain(t.index, wide, c.Hidden, g.in, g.iqk)
	s.Launch(g.k["qsa_idx_query"], cuda.Grid{X: 1, Block: at}, g.iqk, wide, t.normIQ, g.indexFreq, c.IndexHeads, n, half, pos, c.Eps, 1, 1.0,
		g.iq, turns[0], turns[1], turns[2], byRow, byCol, 1)
	if (pos+1)%c.Block == 0 {
		s.Launch(g.k["qsa_idx_compress"], cuda.Grid{X: 1, Block: n}, g.iqk, wide, at, t.filling, t.normIK, g.indexFreq, n, half, c.Block,
			pos, pos/c.Block, c.Eps, 1, 1.0, t.blocks, starts, full, 0, byRow, byCol, 1)
	} else {
		s.Launch(g.k["qsa_idx_tail"], cuda.Grid{X: 1, Block: n}, g.iqk, wide, at, n, c.Block, pos, 0, t.filling)
	}
	const threads = 256
	if full > 0 {
		name, grid := "qsa_idx_scores", cuda.Grid{X: (full + 63) / 64, Block: threads}
		if n%4 == 0 {
			name, grid = "qsa_idx_scores_row", cuda.Over(full, threads)
		}
		s.Launch(g.k[name], grid, g.iq, t.blocks, c.IndexHeads, n, c.Block, pos, 1, float32(1/math.Sqrt(float64(n))), full, g.scores)
	}
	words, one := (full+32)/32, cuda.Grid{X: 1, Block: threads}
	s.Launch(g.k["qsa_topk"], one, g.scores, max(full, 1), pos, c.Block, keep, words, g.chosen)

	// The kernels take a few queries at a time, cut into pieces when that leaves some of the card idle.
	tile, room := max(1, 16/(c.Heads/c.KVHeads)), min(keep, full)+1
	splits := 1
	if c.KVHeads < 2*g.d.Units {
		splits = max(1, min((2*g.d.Units+c.KVHeads-1)/c.KVHeads, room*c.Block/64, maxSplits))
	}
	s.Launch(g.k["qsa_union"], one, g.chosen, words, 1, tile, room, g.entries, g.masks, g.entryCount)
	s.Launch(g.k["attn_qsa_rows"], cuda.Grid{X: c.KVHeads, Y: 1, Z: splits, Block: threads, Shared: 2*16*d*4 + 2*16*4},
		g.q, t.keys, t.values, g.table, g.entries, g.masks, g.entryCount, room, c.Heads, c.KVHeads, d, pos, 1, tile, c.Block,
		float32(1/math.Sqrt(float64(d))), g.context, g.parts)
	if splits > 1 {
		s.Launch(g.k["attn_qsa_combine"], cuda.Grid{X: c.Heads, Block: d}, g.parts, splits, c.Heads, d, g.context)
	}
	s.Launch(g.k["delta_attn_gate"], cuda.Over(heads, 256), g.context, g.gate, heads)
	g.quantize(g.attnOut, heads)
	g.mul(&t.o, g.attnOut, g.out)
}

func (g *gpu) experts(l *gpuLayer) {
	c, s, h, d, k := g.c, g.s, g.c.Hidden, g.c.ExpertDim, g.c.Active
	norm := 0
	if c.NormTopK == nil || *c.NormTopK {
		norm = 1
	}
	const silu = 1
	g.quantize(g.input, h)
	g.mulPlain(l.router, c.Experts, h, g.in, g.routed)
	s.Launch(g.k["moe_route"], cuda.Grid{X: 1, Block: 256}, g.routed, g.noBias, g.picks, g.shares, c.Experts, k, 0, norm, float32(1), 1, 1)
	if g.exact {
		s.Clear(g.out, h)
		for i := range k {
			s.Launch(g.k["gemv_w4f32_moe"], cuda.Grid{X: (2*d + 7) / 8, Block: 256}, l.pairs.codes, g.in, l.pairs.scales, g.picks, i, 2*d, 2*d, h/8, h/32, g.pairs)
			s.Launch(g.k["glu_f32"], cuda.Over(d, 256), g.pairs, g.pairs, 0, d, d, silu, g.gateWork)
			s.Launch(g.k["gemv_w4f32_moe_wacc"], cuda.Grid{X: (h + 7) / 8, Block: 256}, l.down.codes, g.gateWork, l.down.scales, g.picks, g.shares, i, h, h, d/8, d/32, g.out)
		}
	} else {
		s.Launch(g.k["gemv_w4a8_moe_slots"], cuda.Grid{X: (2*d + 7) / 8, Y: k, Block: 256}, l.pairs.codes, g.input.q, l.pairs.scales, g.input.s, g.picks,
			2*d, 2*d, h/8, h/32, g.pairs)
		s.Launch(g.k["glu_quant_rows"], cuda.Grid{X: k, Block: 1024, Shared: 1024 * 4}, g.pairs, 2*d, 0, d, d, silu, g.gates, g.gateScales, g.gateWork)
		s.Launch(g.k["gemv_w4a8_moe_wacc_slots"], cuda.Grid{X: (h + 7) / 8, Block: 256}, l.down.codes, g.gates, l.down.scales, g.gateScales, g.picks, g.shares,
			k, h, h, d/8, d/32, g.out)
	}
	g.mul(&l.sharedPair, g.input, g.sharedPair)
	if g.exact {
		s.Launch(g.k["glu_f32"], cuda.Over(c.SharedDim, 256), g.sharedPair, g.sharedPair, 0, c.SharedDim, c.SharedDim, silu, g.shared.f)
	} else {
		s.Launch(g.k["glu_quant"], cuda.Grid{X: 1, Block: 1024, Shared: 1024 * 4}, g.sharedPair, g.sharedPair, 0, c.SharedDim, c.SharedDim, silu,
			g.shared.q, g.shared.s, g.shared.f)
	}
	g.mul(&l.sharedDown, g.shared, g.sharedOut)
	g.mulPlain(l.sharedIn, 1, h, g.in, g.sh)
	s.Launch(g.k["shared_gate_combine"], cuda.Over(h, 256), g.out, g.sharedOut, g.sh, h, 0)
}

func (g *gpu) addPLE() {
	c, s, p := g.c, g.s, g.ple
	streams := c.Streams * c.Hidden
	s.Upload(p.found, g.m.ple.found.f)
	g.mulPlain(p.key, streams, c.PLEDim, p.found, p.keys)
	g.norms(p.keys, p.normKey, p.keys)
	g.mulPlain(p.value, c.Hidden, c.PLEDim, p.found, p.values)
	g.norms(g.x, p.normQuery, p.queries)
	s.Launch(g.k["q4_ple_gate"], cuda.Grid{X: c.Streams, Block: 256, Shared: 256 * 4}, p.keys, p.queries, p.values, p.gated, c.Hidden,
		float32(1/math.Sqrt(float64(c.Hidden))))
	g.norms(p.gated, p.normConv, p.normed)
	s.Launch(g.k["q4_ple_conv"], cuda.Over(streams, 256), p.normed, p.gated, p.conv, p.past, g.x, streams, c.PLEConv, c.NGram, g.pos)
}
