package main

import (
	"fmt"
	"math"

	"github.com/alixanderthegreat/goin/cuda"
)

// batch runs a card's layers over many tokens of a prompt at once: a row a token. It leaves the state that as
// many steps would.
//
// With fast unset every kernel gives the bits its one-token twin does. With it set, the products run on the
// tensor cores, the f32 ones with their inputs in f16, and the sums are taken in another order.
type batch struct {
	*gpu
	fast        bool
	most        int // rows
	rows, start int // this pass's rows, and the first one's position

	host, found                      []float32
	hyper, norm, up, down, inj, sub  cuda.Buf
	sums                             cuda.Buf // the parts of the streams' long sums
	in, linOut, attnOut              gpuVec
	mixed, conv, z, a, b, rates      cuda.Buf
	lq, lk, recalled                 cuda.Buf
	qg, q, gate, key, value          cuda.Buf
	iqk, iq, scores, chosen          cuda.Buf
	entries, masks, counts, parts    cuda.Buf
	logits, picks, shares, moeOut    cuda.Buf
	pairs                            cuda.Buf
	gates                            gpuVec
	gathered                         gpuVec
	pairRow, pairDst, tiles          cuda.Buf
	sharedPair, sharedOut, sh        cuda.Buf
	shared                           gpuVec
	pleFound, pleKey, pleVal, pleOut cuda.Buf
	partRows                         int
	turns                            cuda.Buf // the rows' spots
	undo                             *undo    // set in a check
	pending                          bool     // the last block's output is still to be added to the streams
}

const (
	tensorTile   = 64       // weight rows a block of the tensor-core kernels
	tensorTiles  = 4        // tiles of rows a block of the tensor-core attention
	maxPartials  = 16 << 20 // floats
	maxPreStream = 4
)

func (g *gpu) rowVec(rows, n int) gpuVec {
	return gpuVec{f: g.alloc(rows * n), q: g.alloc(rows*n/4 + 1), s: g.alloc(rows)}
}

// newBatch makes room for passes of up to rows tokens.
func (g *gpu) newBatch(rows int, fast bool) (*batch, error) {
	c := g.c
	if c.Streams > maxPreStream {
		return nil, fmt.Errorf("batches take at most %d streams", maxPreStream)
	}
	b := &batch{gpu: g, most: rows, fast: fast} // without what own makes
	streams, heads, kv := c.Streams*c.Hidden, c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	keys, values := c.LinKeyHeads*c.LinKeyDim, c.LinValueHeads*c.LinValueDim
	if !c.plain {
		b.norm, b.up, b.down = g.alloc(rows*streams), g.alloc(rows*streams), g.alloc(rows*c.LowRank)
	}
	b.in, b.linOut, b.attnOut = g.rowVec(rows, c.Hidden), g.rowVec(rows, values), g.rowVec(rows, heads)
	if c.plain {
		b.norm = b.in.f
	}
	if fast {
		b.sums = g.alloc(c.Streams * rows * c.LowRank)
	}

	b.mixed, b.conv, b.z = g.alloc(rows*(2*keys+values)), g.alloc(rows*(2*keys+values)), g.alloc(rows*values)
	b.a, b.b, b.rates = g.alloc(rows*c.LinValueHeads), g.alloc(rows*c.LinValueHeads), g.alloc(2*rows*c.LinValueHeads)
	b.lq, b.lk, b.recalled = g.alloc(rows*keys), g.alloc(rows*keys), g.alloc(rows*values)

	b.qg, b.q, b.gate = g.alloc(2*rows*heads), g.alloc(rows*heads), g.alloc(rows*heads)
	b.key, b.value = g.alloc(rows*kv), g.alloc(rows*kv)
	blocks := g.size/c.Block + 1
	b.iqk, b.iq = g.alloc(rows*(c.IndexHeads+1)*c.IndexDim), g.alloc(rows*c.IndexHeads*c.IndexDim)
	b.scores, b.chosen = g.alloc(rows*blocks), g.alloc(rows*(blocks/32+1))
	room := rows * (min(c.Budget/c.Block, blocks) + 1)
	b.entries, b.masks, b.counts = g.alloc(room), g.alloc(room), g.alloc(rows)
	perRow := heads + 2*c.Heads
	b.partRows = max(1, min(rows, maxPartials/(perRow*maxSplits)))
	b.parts = g.alloc(max(maxPartials, b.partRows*maxSplits*perRow))

	pairs := rows * c.Active
	b.logits, b.picks, b.shares = g.alloc(rows*c.Experts), g.alloc(pairs), g.alloc(pairs)
	b.moeOut, b.pairs, b.gates = g.alloc(pairs*c.Hidden), g.alloc(pairs*2*c.ExpertDim), g.rowVec(pairs, c.ExpertDim)
	if fast {
		b.gathered = gpuVec{q: g.alloc(pairs * c.Hidden / 4), s: g.alloc(pairs)}
		b.pairRow, b.pairDst, b.tiles = g.alloc(pairs), g.alloc(pairs), g.alloc(3*(pairs/32+c.Experts))
	}
	b.sharedPair, b.shared = g.alloc(rows*2*c.SharedDim), g.rowVec(rows, c.SharedDim)
	b.sharedOut, b.sh = g.alloc(rows*c.Hidden), g.alloc(rows)
	if g.ple != nil {
		b.found = make([]float32, rows*c.PLEDim)
		b.pleFound, b.pleKey = g.alloc(rows*c.PLEDim), g.alloc(rows*streams)
		b.pleVal, b.pleOut = g.alloc(rows*c.Hidden), g.alloc(rows*streams)
	}
	if p := g.mtp; p != nil {
		p.before, p.turns = g.alloc((rows+1)*streams), g.alloc(turnsFor(c, rows))
	}
	if g.from == 0 || g.mtp != nil {
		b.host = make([]float32, rows*c.Hidden)
	}
	return b, g.err
}

// own makes a batch of up to rows tokens that can run between two layers of the others made so. It has its own of all that
// it still needs after a layer. The rest they share.
func (b *batch) own(rows int, fast bool) (*batch, error) {
	c, o := b.c, *b
	o.most, o.fast = rows, fast
	o.hyper, o.sub = b.alloc(rows*c.Streams*c.Hidden), b.alloc(rows*c.Hidden)
	o.inj, o.turns = b.alloc(rows*c.Streams), b.alloc(turnsFor(c, rows))
	if b.err == nil {
		b.gpu.s.Clear(o.inj, rows*c.Streams) // of a plain model it stays so
	}
	return &o, b.err
}

// run takes the next tokens. in is every row's streams from the card before, and out is for the card after. rest, if there
// is one, is called between layers: it may use the card, but for what is b's own.
func (b *batch) run(ids []int, want bool, in, out []float32, rest func() error) error {
	c, s := b.gpu.c, b.gpu.s
	b.rows, b.start = len(ids), b.pos
	n := c.Streams * c.Hidden
	embedded := cuda.Buf(0)
	if b.from == 0 {
		par(b.rows, func(i int) { b.gpu.m.vector(b.seen, ids[i], b.host[i*c.Hidden:][:c.Hidden]) })
		s.Upload(b.sub, b.host[:b.rows*c.Hidden])
		embedded = b.sub
	} else {
		s.Upload(b.hyper, in[:b.rows*n])
	}
	turns, starts, err := b.turnAt(b.turns, b.start, b.rows)
	if err != nil {
		return err
	}
	b.pending = false
	for i := range b.layers {
		if rest != nil && i > 0 {
			if err := rest(); err != nil {
				return err
			}
		}
		l := &b.layers[i]
		if b.undo != nil {
			r := b.undo.layers[i]
			b.mixed, b.lk, b.rates, b.iqk = r.mixed, r.lk, r.rates, r.iqk
		}
		if b.ple != nil && c.PLELayers[0] == b.from+i+1 {
			b.pre(embedded, nil)
			embedded = 0
			b.addPLE(ids)
		}
		b.mix(&l.attnMix, embedded)
		embedded = 0
		if l.lin != nil {
			b.linear(l.lin)
		} else {
			b.attention(l.attn, turns, starts)
		}
		b.pending = true
		b.mix(&l.moeMix, 0)
		b.experts(l)
		b.pending = true
	}
	b.pre(0, nil)
	b.pos += b.rows
	if b.to < c.Layers {
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(out[:b.rows*n], b.hyper)
	}
	switch {
	case b.undo != nil:
		b.mix(&b.mixer, 0)
		b.quantize(b.in, c.Hidden)
		b.mul(&b.head, b.in, b.undo.logits)
		err = s.Sync()
	case want:
		all := b.x
		b.x = b.hyper + cuda.Buf(4*(b.rows-1)*n)
		err = b.answerTo(&b.mixer, b.answer)
		b.x = all
	default:
		err = s.Sync()
	}
	if err != nil || b.mtp == nil {
		return err
	}
	if u := b.undo; u != nil {
		s.Copy(u.tails, b.hyper, b.rows*n)
		b.iqk = u.mtp
	}
	return b.follow(ids, b.start, b.hyper)
}

// quick is whether the kernels of mix.cu can mix the streams. They keep b.norm in f16.
func (b *batch) quick() bool { return b.fast && b.c.Streams == 4 && b.c.Hidden <= 2048 }

// pre brings the streams up to date, with the embeddings or the last block's output, and for a mixer norms them
// and computes how much of its block's output each will take.
func (b *batch) pre(embedded cuda.Buf, h *gpuHyper) {
	c := b.c
	if embedded == 0 && !b.pending && h == nil {
		return
	}
	n := c.Streams * c.Hidden
	if b.quick() {
		var sub, scale, inject cuda.Buf
		if b.pending {
			sub = b.sub
		}
		if h != nil {
			scale, inject = h.scale, h.inject
		}
		b.gpu.s.Launch(b.k["mix_pre"], cuda.Grid{X: (b.rows + 1) / 2, Block: 256}, b.hyper, embedded, sub, b.inj, scale, inject, b.norm, b.inj, c.Hidden, b.rows, float32(c.Eps))
		b.pending = false
		return
	}
	few := 4*b.rows <= b.d.Units // too few for a kernel with one block a row, which would leave most of the card idle
	if few && b.pending && embedded == 0 {
		b.gpu.s.Launch(b.k["check_inject"], cuda.Grid{X: (n + 255) / 256, Y: b.rows, Block: 256}, b.hyper, b.sub, b.inj, c.Hidden, c.Streams,
			1/float32(c.Streams))
		b.pending = false
	}
	if few && h != nil {
		b.pre(embedded, nil)
		b.norms(b.hyper, h.scale, b.norm)
		if h.inject != 0 {
			b.mulSame(h.inject, c.Streams, n, b.norm, b.inj)
		}
		return
	}
	var sub, inj, scale, inject cuda.Buf
	if b.pending {
		sub, inj = b.sub, b.inj
	}
	if h != nil {
		scale, inject = h.scale, h.inject
	}
	b.gpu.s.Launch(b.k["q4_hc_pre_rows"], cuda.Grid{X: b.rows, Block: 256}, b.hyper, embedded, sub, inj, scale, inject, b.norm, b.inj,
		c.Hidden, c.Streams, 1/float32(c.Streams), c.Eps)
	b.pending = false
}

func (b *batch) mix(h *gpuHyper, embedded cuda.Buf) {
	c, s, part := b.c, b.gpu.s, 1/float32(b.c.Streams)
	b.pre(embedded, h)
	if c.plain { // b.norm is b.in.f
		return
	}
	if b.quick() {
		s.Launch(b.k["mix_down"], cuda.Grid{X: (c.LowRank + 63) / 64, Y: (b.rows + 63) / 64, Z: c.Streams, Block: 256},
			h.down.codes, h.down.scales, b.norm, c.LowRank, h.down.cols, b.rows, c.Streams, b.sums)
		s.Launch(b.k["mix_act"], cuda.Over(b.rows*c.LowRank, 256), b.sums, b.rows*c.LowRank, c.Streams, part, b.down)
		s.Launch(b.k["mix_up"], cuda.Grid{X: c.Hidden / 16, Y: (b.rows + 63) / 64, Block: 256},
			h.up.codes, h.up.scales, b.down, b.norm, c.Hidden, c.LowRank, b.rows, b.in.f)
		return
	}
	b.mulMix(&h.down, b.norm, b.down)
	s.Launch(b.k["q4_hc_down_act"], cuda.Over(b.rows*c.LowRank, 256), b.down, b.rows*c.LowRank, part)
	b.mulMix(&h.up, b.down, b.up)
	s.Launch(b.k["q4_hc_mix_rows"], cuda.Grid{X: (c.Hidden + 255) / 256, Y: b.rows, Block: 256}, b.up, b.norm, b.in.f, c.Hidden, c.Streams, part)
}

func (b *batch) mulMix(w *gpuMat, x, y cuda.Buf) {
	b.gpu.s.Launch(b.k["gemv_w4f32_rows"], cuda.Grid{X: (w.rows + 7) / 8, Y: b.rows, Block: 256},
		w.codes, x, w.scales, w.rows, w.cols/8, w.cols/32, b.rows, y)
}

func (b *batch) mulPlain(w cuda.Buf, rows, cols int, x, y cuda.Buf) {
	if !b.fast || rows < 64 || cols%32 != 0 {
		b.mulSame(w, rows, cols, x, y)
		return
	}
	b.gpu.s.Launch(b.k["mul_plain"], cuda.Grid{X: (rows + 63) / 64, Y: (b.rows + 63) / 64, Block: 256}, w, x, rows, cols, b.rows, y)
}

// mulSame is mulPlain with a step's bits.
func (b *batch) mulSame(w cuda.Buf, rows, cols int, x, y cuda.Buf) {
	if rows*b.rows <= 8*b.d.Units { // a block for each number, if the card can run them all at once
		b.gpu.s.Launch(b.k["gemv_f32_f32_rows"], cuda.Grid{X: rows, Y: b.rows, Block: 256, Shared: 256 * 4}, w, x, rows, cols, y)
		return
	}
	b.gpu.s.Launch(b.k["q4_gemm_f32_rows"], cuda.Grid{X: (rows + 3) / 4, Y: (b.rows + 7) / 8, Block: 256}, w, x, rows, cols, b.rows, y)
}

func (b *batch) norms(x, scale, y cuda.Buf) {
	b.gpu.s.Launch(b.k["q4_group_norm_rows"], cuda.Grid{X: b.c.Streams, Y: b.rows, Block: 256, Shared: 256 * 8}, x, scale, y, b.c.Hidden, b.c.Eps)
}

func (b *batch) quantize(v gpuVec, n int) {
	b.gpu.s.Launch(b.k["quant_vec_batched"], cuda.Grid{X: b.rows, Block: 256, Shared: 256 * 4}, v.f, n, v.q, v.s, b.rows)
}

func (b *batch) mul(w *gpuMat, x gpuVec, y cuda.Buf) {
	name, grid := "gemv_w4a8_rn", cuda.Grid{X: (w.rows + 15) / 16, Block: 256}
	switch m := b.rows; {
	case b.fast:
		tile := min((m+15)/16*16, 64)
		name, grid = fmt.Sprintf("gemm_w4a8_tc80_bm%d", tile), cuda.Grid{X: (w.rows + tensorTile - 1) / tensorTile, Y: (m + tile - 1) / tile, Block: 128}
	case m >= 16:
		name, grid = "gemv_w4a8_tile", cuda.Grid{X: (m + 15) / 16, Y: (w.rows + 31) / 32, Block: 512}
	}
	b.gpu.s.Launch(b.k[name], grid, w.codes, x.q, w.scales, x.s, none, w.rows, w.cols/8, w.cols/32, b.rows, y, 0)
}

func (b *batch) linear(n *gpuLinear) {
	c, s, m := b.c, b.gpu.s, b.rows
	kd, vd, heads := c.LinKeyDim, c.LinValueDim, c.LinValueHeads
	keys, values := c.LinKeyHeads*kd, heads*vd
	all := 2*keys + values
	b.quantize(b.in, c.Hidden)
	b.mul(&n.qkv, b.in, b.mixed)
	b.mul(&n.z, b.in, b.z)
	b.mulPlain(n.a, heads, c.Hidden, b.in.f, b.a)
	b.mulPlain(n.b, heads, c.Hidden, b.in.f, b.b)
	b.convolve(n, b.mixed)
	s.Launch(b.k["delta_gates_rows"], cuda.Over(m*heads, 64), b.b, b.a, n.bias, n.rate, b.rates, heads, m, float32(1))
	s.Launch(b.k["delta_norm_rows"], cuda.Grid{X: c.LinKeyHeads, Y: m, Block: 128, Shared: 2 * 128 * 4},
		b.conv, b.lq, b.lk, c.LinKeyHeads, kd, keys, all, float32(1/math.Sqrt(float64(kd))))
	b.recall(n, b.lq, b.lk, b.rates)
	if b.fast && c.OutputGate == "sigmoid" {
		s.Launch(b.k["out_norm"], cuda.Grid{X: heads, Y: (m + 7) / 8, Block: 256}, b.recalled, b.z, n.scale, b.linOut.f, heads, vd, m, float32(c.Eps))
		b.quantize(b.linOut, values)
		b.mul(&n.o, b.linOut, b.sub)
		return
	}
	norm, shared := "delta_gnorm_rows", 128*4
	if c.OutputGate == "sigmoid" {
		norm, shared = "q4_gnorm_sig_rows", 128*8
	}
	s.Launch(b.k[norm], cuda.Grid{X: heads, Y: m, Block: 128, Shared: shared}, b.recalled, b.z, n.scale, b.linOut.f, heads, vd, float32(c.Eps))
	b.quantize(b.linOut, values)
	b.mul(&n.o, b.linOut, b.sub)
}

// convolve mixes every row with the ones before it, and moves the past on.
func (b *batch) convolve(n *gpuLinear, mixed cuda.Buf) {
	c := b.c
	all := 2*c.LinKeyHeads*c.LinKeyDim + c.LinValueHeads*c.LinValueDim
	if past := c.LinConv - 1; b.fast && past == 3 && b.rows >= past {
		b.gpu.s.Launch(b.k["conv_rows"], cuda.Grid{X: (all + 255) / 256, Y: (b.rows + 15) / 16, Block: 256}, mixed, n.conv, n.past, b.conv, all, b.rows)
		b.gpu.s.Copy(n.past, mixed+cuda.Buf(4*(b.rows-past)*all), past*all)
		return
	}
	b.gpu.s.Launch(b.k["delta_conv_rows"], cuda.Over(all, 256), mixed, n.conv, n.past, b.conv, all, c.LinConv, b.rows)
}

// recall reads the state for every row, and moves it on.
func (b *batch) recall(n *gpuLinear, lq, lk, rates cuda.Buf) {
	c, s := b.c, b.gpu.s
	kd, vd, heads := c.LinKeyDim, c.LinValueDim, c.LinValueHeads
	keys, values := c.LinKeyHeads*kd, heads*vd
	all := 2*keys + values
	if kd == 128 && vd == 128 {
		name := "delta_rule_rows_128"
		if b.fast {
			name = "recall"
		}
		s.Launch(b.k[name], cuda.Grid{X: heads, Block: 128}, lq, lk, b.conv, rates, n.state, b.recalled,
			heads, heads/c.LinKeyHeads, 2*keys, keys, all, b.rows)
	} else {
		s.Launch(b.k["delta_rule_rows"], cuda.Over(values, 128), lq, lk, b.conv, rates, n.state, b.recalled,
			heads, kd, vd, heads/c.LinKeyHeads, 2*keys, keys, all, b.rows)
	}
}

// splits is how many pieces to cut the keys of tiles tiles into, so that the card has enough to do.
func (b *batch) splits(tiles, room int) int {
	c, blocks := b.c, tiles*b.c.KVHeads
	if blocks >= 2*b.d.Units {
		return 1
	}
	return max(1, min((2*b.d.Units+blocks-1)/blocks, room*c.Block/64, maxSplits))
}

// index scores the full blocks of tokens for every row.
func (b *batch) index(t *gpuAttention, turns [3]cuda.Buf, full int) {
	c, s, m, pos, n := b.c, b.gpu.s, b.rows, b.start, b.c.IndexDim
	s.Launch(b.k["qsa_idx_query"], cuda.Grid{X: m, Block: c.IndexHeads * n}, b.iqk, (c.IndexHeads+1)*n, t.normIQ, b.indexFreq, c.IndexHeads, n,
		c.rotaryDim/2, pos, c.Eps, 1, 1.0, b.iq, turns[0], turns[1], turns[2], 3*c.Rope.Section[1], 3*c.Rope.Section[2], 1)
	const threads = 256
	switch {
	case full > 0 && b.fast && c.IndexHeads == 4 && n%32 == 0:
		s.Launch(b.k["index_scores"], cuda.Grid{X: (full + 127) / 128, Y: (m + 63) / 64, Block: threads}, b.iq, t.blocks, n, c.Block,
			pos, m, float32(1/math.Sqrt(float64(n))), full, b.scores)
	case full > 0:
		name, grid := "qsa_idx_scores", cuda.Grid{X: (full + 63) / 64, Y: (m + 31) / 32, Block: threads}
		switch { // all with the same bits
		case m > 32:
			name, grid = "qsa_idx_scores_wide", cuda.Grid{X: (full + 127) / 128, Y: (m + 63) / 64, Block: threads}
		case m <= 8 && n%4 == 0:
			name, grid = "qsa_idx_scores_row", cuda.Grid{X: (full + threads - 1) / threads, Y: m, Block: threads}
		}
		s.Launch(b.k[name], grid, b.iq, t.blocks, c.IndexHeads, n, c.Block,
			pos, m, float32(1/math.Sqrt(float64(n))), full, b.scores)
	}
}

func (b *batch) attention(t *gpuAttention, turns [3]cuda.Buf, starts cuda.Buf) {
	c, s, d, m, pos := b.c, b.gpu.s, b.c.HeadDim, b.rows, b.start
	heads := c.Heads * d
	b.quantize(b.in, c.Hidden)
	b.mul(&t.q, b.in, b.qg)
	s.Launch(b.k["delta_qsplit"], cuda.Over(m*heads, 256), b.qg, b.q, b.gate, m*heads, d)
	b.remember(t, turns, starts)

	full, keep := (pos+m)/c.Block, c.Budget/c.Block
	const threads = 256
	if !c.plain {
		b.index(t, turns, full)
	}
	words := (full + 32) / 32
	s.Launch(b.k["qsa_topk"], cuda.Grid{X: m, Block: threads}, b.scores, max(full, 1), pos, c.Block, keep, words, b.chosen)

	tile := 1
	if b.fast {
		tile = max(1, 16/(c.Heads/c.KVHeads))
	}
	// The tensor cores take 8 queries of a tile at a time, and widths that are powers of two.
	each := c.Heads / c.KVHeads
	tensor := b.fast && 8%each == 0 && d >= 32 && d&(d-1) == 0
	if tensor {
		tile = 8 / each
	}
	tiles, room := (m+tile-1)/tile, min(tile*(keep+1), full+1)
	s.Launch(b.k["qsa_union"], cuda.Grid{X: tiles, Block: threads}, b.chosen, words, m, tile, room, b.entries, b.masks, b.counts)
	attend := func(row, rows, splits int) {
		from := cuda.Buf(4 * (row / tile))
		at := cuda.Buf(4 * row * heads)
		s.Launch(b.k["attn_qsa_rows"], cuda.Grid{X: c.KVHeads, Y: (rows + tile - 1) / tile, Z: splits, Block: threads, Shared: 2*16*d*4 + 2*16*4},
			b.q+at, t.keys, t.values, b.table, b.entries+from*cuda.Buf(room), b.masks+from*cuda.Buf(room), b.counts+from, room,
			c.Heads, c.KVHeads, d, pos+row, rows, tile, c.Block, float32(1/math.Sqrt(float64(d))), b.attnOut.f+at, b.parts)
		if splits > 1 {
			s.Launch(b.k["attn_qsa_combine"], cuda.Grid{X: c.Heads, Y: rows, Block: d}, b.parts, splits, c.Heads, d, b.attnOut.f+at)
		}
	}
	if tensor {
		blocks := (tiles + tensorTiles - 1) / tensorTiles
		splits := max(1, min(b.splits(blocks, room), maxPartials/(m*(heads+2*c.Heads))))
		s.Launch(b.k["attn_qsa_rows_mma"], cuda.Grid{X: c.KVHeads, Y: blocks, Z: splits, Block: 32 * tensorTiles}, b.q, t.keys, t.values, b.table,
			b.entries, b.masks, b.counts, room, c.Heads, c.KVHeads, d, pos, m, tile, c.Block, float32(1/math.Sqrt(float64(d))), b.attnOut.f, b.parts)
		if splits > 1 {
			s.Launch(b.k["attn_qsa_combine"], cuda.Grid{X: c.Heads, Y: m, Block: d}, b.parts, splits, c.Heads, d, b.attnOut.f)
		}
	} else if b.fast {
		attend(0, m, max(1, min(b.splits(tiles, room), maxPartials/(m*(heads+2*c.Heads)))))
	} else { // as many pieces for each row as a step takes there
		of := func(row int) int { return b.splits(1, min(keep, (pos+row+1)/c.Block)+1) }
		for row := 0; row < m; {
			rows := 1
			for rows < b.partRows && row+rows < m && of(row+rows) == of(row) {
				rows++
			}
			attend(row, rows, of(row))
			row += rows
		}
	}
	s.Launch(b.k["delta_attn_gate"], cuda.Over(m*heads, 256), b.attnOut.f, b.gate, m*heads)
	b.quantize(b.attnOut, heads)
	b.mul(&t.o, b.attnOut, b.sub)
}

// remember puts the rows' keys, values and index keys in the cache. It turns the queries too, if there are any.
func (b *batch) remember(t *gpuAttention, turns [3]cuda.Buf, starts cuda.Buf) {
	c, s, d, m, pos := b.c, b.gpu.s, b.c.HeadDim, b.rows, b.start
	half := c.rotaryDim / 2
	b.mul(&t.k, b.in, b.key)
	b.mul(&t.v, b.in, b.value)
	s.Launch(b.k["qk_norm_batched"], cuda.Grid{X: c.Heads + c.KVHeads, Y: m, Block: 128, Shared: 128 * 8},
		b.q, b.key, t.normQ, t.normK, c.Heads, c.KVHeads, d, float32(c.Eps), 1, m)
	byRow, byCol := 3*c.Rope.Section[1], 3*c.Rope.Section[2]
	s.Launch(b.k["rope_kv_mrope_batched"], cuda.Grid{X: (c.Heads*half + c.KVHeads*(d-half) + 255) / 256, Y: m, Block: 256},
		b.q, b.key, b.value, b.freq, t.keys, t.values, b.table, c.Heads, c.KVHeads, d, pos, half, m, float32(1),
		turns[0], turns[1], turns[2], byRow, byCol, 1)

	if c.plain {
		return
	}
	n, wide := c.IndexDim, (c.IndexHeads+1)*c.IndexDim
	first, full := pos/c.Block, (pos+m)/c.Block
	b.mulPlain(t.index, wide, c.Hidden, b.in.f, b.iqk)
	if full > first {
		s.Launch(b.k["qsa_idx_compress"], cuda.Grid{X: full - first, Block: n}, b.iqk, wide, c.IndexHeads*n, t.filling, t.normIK, b.indexFreq, n, half,
			c.Block, pos, first, c.Eps, 1, 1.0, t.blocks, starts, full, 0, byRow, byCol, 1)
	}
	b.fill(t, b.iqk)
}

// fill keeps the index keys of the block that the rows leave unfinished.
func (b *batch) fill(t *gpuAttention, iqk cuda.Buf) {
	c, n := b.c, b.c.IndexDim
	if c.plain {
		return
	}
	if row := max((b.start+b.rows)/c.Block*c.Block-b.start, 0); row < b.rows {
		b.gpu.s.Launch(b.k["qsa_idx_tail"], cuda.Grid{X: b.rows - row, Block: n}, iqk, (c.IndexHeads+1)*n, c.IndexHeads*n, n, c.Block, b.start, row, t.filling)
	}
}

const actSilu = 1

// glu gates rows of pairs with silu, and quantizes them.
func (b *batch) glu(pairs cuda.Buf, rows, n int, y gpuVec) {
	b.gpu.s.Launch(b.k["glu_quant_rows"], cuda.Grid{X: rows, Block: 256, Shared: 32 * 4}, pairs, 2*n, 0, n, n, actSilu, y.q, y.s, y.f)
}

func (b *batch) experts(l *gpuLayer) {
	c, s, h, d, m := b.c, b.gpu.s, b.c.Hidden, b.c.ExpertDim, b.rows
	norm := 0
	if c.NormTopK == nil || *c.NormTopK {
		norm = 1
	}
	b.quantize(b.in, h)
	b.mulPlain(l.router, c.Experts, h, b.in.f, b.logits)
	s.Launch(b.k["q4_route_rows"], cuda.Grid{X: m, Block: 256}, b.logits, b.noBias, b.picks, b.shares, c.Experts, c.Active, 0, norm, float32(1))
	if b.fast {
		b.grouped(l)
	} else {
		pairs := m * c.Active
		s.Launch(b.k["gemv_w4a8_moe_pairs"], cuda.Grid{X: (2*d + 7) / 8, Y: pairs, Block: 256}, l.pairs.codes, b.in.q, l.pairs.scales, b.in.s, b.picks,
			2*d, 2*d, h/8, h/32, c.Active, m, 1, 0, b.pairs)
		b.glu(b.pairs, pairs, d, b.gates)
		s.Launch(b.k["gemv_w4a8_moe_pairs"], cuda.Grid{X: (h + 7) / 8, Y: pairs, Block: 256}, l.down.codes, b.gates.q, l.down.scales, b.gates.s, b.picks,
			h, h, d/8, d/32, c.Active, m, 0, 1, b.moeOut)
	}
	b.mul(&l.sharedPair, b.in, b.sharedPair)
	b.glu(b.sharedPair, m, c.SharedDim, b.shared)
	b.mul(&l.sharedDown, b.shared, b.sharedOut)
	b.mulPlain(l.sharedIn, 1, h, b.in.f, b.sh)
	s.Launch(b.k["q4_moe_fold_rows"], cuda.Over(m*h, 256), b.sub, b.moeOut, b.shares, b.sharedOut, b.sh, c.Active, h, m)
}

// grouped runs the experts on the tensor cores, each over all the rows that picked it. For that the host must
// see the picks, so it waits for them.
func (b *batch) grouped(l *gpuLayer) {
	c, s, h, d, m := b.c, b.gpu.s, b.c.Hidden, b.c.ExpertDim, b.rows
	pairs := m * c.Active
	picks := make([]uint32, pairs)
	if err := s.Sync(); err != nil {
		return // the stream keeps it
	}
	s.Check(cuda.Download(picks, b.picks))
	by, used := make([][]int, c.Experts), 0
	for i, e := range picks {
		if int(e) >= c.Experts {
			s.Check(fmt.Errorf("expert %d of %d", e, c.Experts))
			return
		}
		if by[e] == nil {
			used++
		}
		by[e] = append(by[e], i)
	}
	tile := 64
	if pairs <= 40*used {
		tile = 32
	}
	var row, dst, tiles []uint32
	for e, list := range by {
		for i, p := range list {
			if i%tile == 0 {
				tiles = append(tiles, uint32(e), uint32(len(row)), uint32(min(tile, len(list)-i)))
			}
			row, dst = append(row, uint32(p/c.Active)), append(dst, uint32(p%c.Active*m+p/c.Active))
		}
	}
	s.Check(cuda.Upload(b.pairRow, row))
	s.Check(cuda.Upload(b.pairDst, dst))
	s.Check(cuda.Upload(b.tiles, tiles))
	s.Launch(b.k["q4_gather_rows"], cuda.Grid{X: pairs, Block: 256}, b.in.q, b.in.s, b.pairRow, h/4, b.gathered.q, b.gathered.s)
	mul := func(w *gpuMat, rows int, x gpuVec, to, y cuda.Buf) {
		s.Launch(b.k[fmt.Sprintf("gemm_w4a8_tc80_grouped_bm%d", tile)], cuda.Grid{X: (rows + tensorTile - 1) / tensorTile, Y: len(tiles) / 3, Block: 128},
			w.codes, x.q, w.scales, x.s, b.tiles, to, rows, w.cols/8, w.cols/32, y)
	}
	mul(&l.pairs, 2*d, b.gathered, none, b.pairs)
	b.glu(b.pairs, pairs, d, b.gates)
	mul(&l.down, h, b.gates, b.pairDst, b.moeOut)
}

func (b *batch) addPLE(ids []int) {
	c, s, p, m := b.c, b.gpu.s, b.ple, b.rows
	streams, table := c.Streams*c.Hidden, b.gpu.m.ple
	table.lookup(ids, b.found)
	s.Upload(b.pleFound, b.found[:m*c.PLEDim])
	b.mulPlain(p.key, streams, c.PLEDim, b.pleFound, b.pleKey)
	b.norms(b.pleKey, p.normKey, b.pleKey)
	b.mulPlain(p.value, c.Hidden, c.PLEDim, b.pleFound, b.pleVal)
	b.norms(b.hyper, p.normQuery, b.norm)
	s.Launch(b.k["q4_ple_gate_rows"], cuda.Grid{X: c.Streams, Y: m, Block: 256, Shared: 256 * 4}, b.pleKey, b.norm, b.pleVal, b.pleOut, c.Hidden,
		float32(1/math.Sqrt(float64(c.Hidden))))
	normed := b.up
	if b.undo != nil {
		normed = b.undo.ple
	}
	b.norms(b.pleOut, p.normConv, normed)
	s.Launch(b.k["q4_ple_conv_rows"], cuda.Over(streams, 256), normed, b.pleOut, p.conv, p.past, b.hyper, streams, c.PLEConv, c.NGram, b.start, m)
}
