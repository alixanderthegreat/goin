package main

import (
	"errors"
	"fmt"
	"math"

	"github.com/alixanderthegreat/goin/cuda"
)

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
