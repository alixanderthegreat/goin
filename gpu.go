package main

import (
	"math"

	"github.com/alixanderthegreat/goin/cuda"
)

// gpu is one card's part. It takes the weights of a loaded model, and its n-gram table, which stays on the
// host; it uses none of that model's own state but the last few tokens the table is looked up by.
//
// The kernels multiply int4 weights by a vector quantized to int8 with one scale. When exact is set they take
// the vector as it is: slower, but close enough to the reference to test everything else against it. Then the cache
// of keys and values is f32 too, and not f16.
type gpu struct {
	board
	m     *model
	c     *config
	exact bool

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
	state  []float32 // where to put what the model made of the last token, or nil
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

func newGPU(m *model, index, from, to, size, pool int, exact bool) (*gpu, error) {
	g := &gpu{m: m, c: m.c, exact: exact, from: from, to: to, size: pagesOf(size) * pageTokens, pool: pagesOf(pool) * pageTokens}
	kernels := func(d *cuda.Device) (map[string]cuda.Func, error) { return d.Kernels(!exact) }
	if err := g.open(index, kernels, func() error { g.upload(); return nil }); err != nil {
		return nil, err
	}
	return g, nil
}

// newSeq makes room for a sequence's own part.
func (g *gpu) newSeq() (gpuSeq, error) {
	c := g.c
	index := (g.size/c.Block + 1) * c.IndexDim
	own := gpuSeq{all: g.alloc(g.keeps())}
	for _, l := range g.layers {
		var blocks cuda.Buf
		if l.lin == nil {
			blocks = g.alloc(index) // none for a plain model
		}
		own.blocks = append(own.blocks, blocks)
	}
	if g.mtp != nil {
		own.blocks = append(own.blocks, g.alloc(index))
	}
	return own, g.err
}

// use puts a sequence in place: what the card runs next is its.
func (g *gpu) use(q *seq, part int) (err error) {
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
	g.pos, g.answer, g.state, g.seen, g.spots = q.at[part], q.logits, q.state, q.seen, q.spots
	g.table, err = q.upload(part)
	return err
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
		} else if !c.plain {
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
	if g.state != nil {
		if err := cuda.Download(g.state, g.input.f); err != nil {
			return err
		}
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
	if c.plain {
		g.norms(g.x, h.scale, g.in)
		return
	}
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
		x = append(x, g.spots[b*g.c.Block][:3]...)
	}
	return turns, starts, cuda.Upload(to, x)
}

// index computes this token's query of the index, its key's part in the block being filled, and the scores of the full blocks.
func (g *gpu) index(t *gpuAttention, turns [3]cuda.Buf, starts cuda.Buf, full int) {
	c, s, pos, half := g.c, g.s, g.pos, g.c.rotaryDim/2
	byRow, byCol := 3*c.Rope.Section[1], 3*c.Rope.Section[2]
	n, wide := c.IndexDim, (c.IndexHeads+1)*c.IndexDim
	at := c.IndexHeads * n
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

	full, keep := (pos+1)/c.Block, c.Budget/c.Block
	const threads = 256
	if !c.plain {
		g.index(t, turns, starts, full)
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
