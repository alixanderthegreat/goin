package main

import (
	"math"
	"slices"

	"github.com/alixanderthegreat/goin/cuda"
)

// mtp is the model's own guesser: one more layer, which makes the streams after a token and the token that came next into
// the streams after that one. It was trained to go on from its own streams too, so it can guess several tokens in a row.
type mtp struct {
	embed, hidden mat // of the token, and of each stream
	normE, normH  []float32
	layer         layer
	mixer         hyper
}

func newMTP(l *loader) *mtp {
	c := l.c
	return &mtp{
		embed:  l.plain("mtp.fc_embedding.weight", c.Hidden, c.Hidden),
		hidden: l.plain("mtp.fc_hidden.weight", c.Hidden, c.Hidden),
		normE:  l.vector("mtp.pre_fc_norm_embedding.weight", c.Hidden, 1),
		normH:  l.vector("mtp.pre_fc_norm_hidden.weight", c.Streams*c.Hidden, 1), // over all the streams together
		layer:  newLayer(l, "mtp.layers.0.", "indexed_attention"),
		mixer:  newHyper(l, "mtp.hyper_connection_mixer.", "", false),
	}
}

// gpuMTP is the guesser on the last card. Its attention has keys and values for every token but the last, each made of the
// streams after that token and the one that came next: follow puts them there after each step and batch.
type gpuMTP struct {
	embed, hidden, normE, normH cuda.Buf
	layer                       gpuLayer
	mixer                       gpuHyper

	tail   cuda.Buf // the streams after the sequence's last token
	before cuda.Buf // the streams before each token of a pass
	turns  cuda.Buf // its own, as it runs on after the pass
	spare  cuda.Buf // the index keys that a guess writes over
	host   []float32
}

func (g *gpu) newMTP(p *mtp) *gpuMTP {
	c := g.c
	return &gpuMTP{
		embed: g.plain(&p.embed), hidden: g.plain(&p.hidden), normE: g.offsets(p.normE), normH: g.offsets(p.normH),
		layer: g.layer(&p.layer), mixer: g.hyper(&p.mixer),
		spare: g.alloc(c.Block * c.IndexDim), host: make([]float32, min(c.Vocab, guessable)),
	}
}

// guessable is how many tokens are up for a guess, from the first: a tokenizer's order is that of how common they were in
// its training text, so the rest would cost more time than they save. In real replies 99.8% were among these.
const guessable = 98304

// follow brings the guesser up to a pass that took ids from the position start on and left their streams in x. The stream
// goes on with it while the host does something else.
func (b *batch) follow(ids []int, start int, x cuda.Buf) error {
	c, s, p := b.c, b.gpu.s, b.mtp
	n, h := c.Streams*c.Hidden, c.Hidden
	row := cuda.Buf(4 * n)
	s.Copy(p.before, p.tail, n)
	s.Copy(p.before+row, x, len(ids)*n)
	s.Copy(p.tail, x+cuda.Buf(len(ids)-1)*row, n)
	before := p.before
	if start == 0 { // nothing comes before the first
		ids, before = ids[1:], before+row
	} else {
		start--
	}
	if len(ids) == 0 {
		return s.Err()
	}
	b.rows, b.start = len(ids), start
	defer func(fast bool) { b.fast = fast }(b.fast)
	b.fast = b.fast && b.rows >= 16
	par(b.rows, func(i int) { b.gpu.m.vector(b.seen, ids[i], b.host[i*h:][:h]) })
	s.Upload(b.in.f, b.host[:b.rows*h])
	s.Launch(b.k["q4_group_norm_rows"], cuda.Grid{X: 1, Y: b.rows, Block: 256, Shared: 256 * 8}, b.in.f, p.normE, b.in.f, h, c.Eps)
	b.mulPlain(p.embed, h, h, b.in.f, b.sub)
	s.Launch(b.k["q4_group_norm_rows"], cuda.Grid{X: 1, Y: b.rows, Block: 256, Shared: 256 * 8}, before, p.normH, b.norm, n, c.Eps)
	b.rows *= c.Streams
	b.mulPlain(p.hidden, h, h, b.norm, b.hyper)
	b.rows /= c.Streams
	s.Clear(b.inj, b.rows*c.Streams) // adds b.sub to every stream as it is
	b.pending = true
	b.mix(&p.layer.attnMix, 0)
	turns, starts, err := b.turnAt(p.turns, start, b.rows)
	if err != nil {
		return err
	}
	b.quantize(b.in, h)
	b.remember(p.layer.attn, turns, starts)
	return s.Err()
}

// guess gives up to most tokens after id, which comes next. It stops where they are all right with a chance below least.
// The sequence stays as it was: whatever it takes next writes over what the guesses left.
func (g *gpu) guess(id, most int, least float64) (ids []int, err error) {
	c, s, p, b := g.c, g.s, g.mtp, g.small
	n, h := c.Streams*c.Hidden, c.Hidden
	filling, size := p.layer.attn.filling, c.Block*c.IndexDim
	s.Copy(p.spare, filling, size)
	defer func(pos int) {
		g.pos = pos
		s.Copy(filling, p.spare, size)
	}(g.pos)
	streams, sure := p.tail, 1.0
	for g.pos--; len(ids) < most; g.pos++ {
		g.m.vector(g.seen, id, g.row)
		s.Upload(g.last, g.row)
		s.Launch(g.k["q4_group_norm"], cuda.Grid{X: 1, Block: 256, Shared: 256 * 8}, g.last, p.normE, g.last, h, c.Eps)
		g.mulPlain(p.embed, h, h, g.last, g.out)
		s.Launch(g.k["q4_group_norm"], cuda.Grid{X: 1, Block: 256, Shared: 256 * 8}, streams, p.normH, g.normed, n, c.Eps)
		b.rows = c.Streams
		b.mulSame(p.hidden, h, h, g.normed, g.x)
		s.Clear(g.inject, c.Streams) // adds g.out to every stream as it is
		g.addOut()
		turns, starts, err := g.turn(1)
		if err != nil {
			return nil, err
		}
		g.block(&p.layer, turns, starts)
		if err := g.answerTo(&p.mixer, p.host); err != nil {
			return nil, err
		}
		best, chance := likeliest(p.host)
		if sure *= chance; !(sure >= least) {
			break
		}
		id, streams = best, g.x
		ids = append(ids, id)
	}
	return ids, nil
}

// likeliest gives the first choice and its probability.
func likeliest(logits []float32) (id int, chance float64) {
	const piece = 1 << 14
	pieces := (len(logits) + piece - 1) / piece
	tops, sums := make([]int, pieces), make([]float64, pieces)
	par(pieces, func(i int) { tops[i] = i*piece + argmax(logits[i*piece:min((i+1)*piece, len(logits))]) })
	for _, x := range tops {
		if logits[x] > logits[id] {
			id = x
		}
	}
	best := logits[id]
	par(pieces, func(i int) {
		for _, x := range logits[i*piece : min((i+1)*piece, len(logits))] {
			if x > best-16 { // the others add up to little
				sums[i] += math.Exp(float64(x - best))
			}
		}
	})
	sum := 0.0
	for _, x := range sums {
		sum += x
	}
	return id, 1 / sum
}

// guess gives up to most tokens that the model expects after id, which comes next.
func (q *seq) guess(id, most int) (f fork, err error) {
	at, last := q.at[0], len(q.parts)-1
	most = min(most, mostOwn, q.holds()-at)
	if q.parts[last].mtp == nil || q.parts[last].small == nil || at == 0 || most <= 0 {
		return f, nil
	}
	if err := q.lay(slices.Repeat([]int{id}, most)); err != nil { // any text takes the same places
		return f, err
	}
	err = q.on(last, func(g *gpu) (err error) {
		ids, err := g.guess(id, most, leastRight)
		f.ids = append([]int{id}, ids...)
		return err
	})
	return f, err
}

// leastRight is the chance of being right that a guess must have to be worth its row in a check. The guesser is too sure of
// itself: of those it gives 0.6 to 0.7, fewer than half are right.
const leastRight = 0.7
