package main

import (
	"math"
	"slices"
)

// attention looks at a budget of earlier tokens: an index scores blocks of c.Block tokens and the best are
// used, with the tokens of the block still being filled. A plain model has no index, and looks at every token.
type attention struct {
	q, k, v, o, index mat
	normQ, normK      []float32
	normIQ, normIK    []float32
	keys, values      rows
	blocks            rows      // the index: a key for every full block
	filling           []float32 // the sum of the current block's index keys
	cos, sin          []float32 // the rotation at the current block's first token
	scores, sorted    []float32
}

func newAttention(l *loader, at string) *attention {
	c := l.c
	t := &attention{
		q:      l.weight(at+"q_proj.weight", 2*c.Heads*c.HeadDim, c.Hidden),
		k:      l.weight(at+"k_proj.weight", c.KVHeads*c.HeadDim, c.Hidden),
		v:      l.weight(at+"v_proj.weight", c.KVHeads*c.HeadDim, c.Hidden),
		o:      l.weight(at+"o_proj.weight", c.Hidden, c.Heads*c.HeadDim),
		normQ:  l.vector(at+"q_norm.weight", c.HeadDim, 1),
		normK:  l.vector(at+"k_norm.weight", c.HeadDim, 1),
		keys:   rows{width: c.KVHeads * c.HeadDim},
		values: rows{width: c.KVHeads * c.HeadDim},
	}
	if c.plain {
		return t
	}
	t.index = l.weight(at+"indexer.index_qk_proj.weight", (c.IndexHeads+1)*c.IndexDim, c.Hidden)
	t.normIQ = l.vector(at+"indexer.q_layernorm.weight", c.IndexDim, 1)
	t.normIK = l.vector(at+"indexer.k_layernorm.weight", c.IndexDim, 1)
	t.blocks, t.filling = rows{width: c.IndexDim}, make([]float32, c.IndexDim)
	t.cos, t.sin = make([]float32, c.rotaryDim/2), make([]float32, c.rotaryDim/2)
	return t
}

// rows is a growing list of rows, in pages so that growing never copies.
type rows struct {
	width, n int
	pages    [][]float32
}

const pageRows = 256

func (r *rows) add() []float32 {
	if r.n%pageRows == 0 {
		r.pages = append(r.pages, make([]float32, pageRows*r.width))
	}
	r.n++
	return r.at(r.n - 1)
}

func (r *rows) at(i int) []float32 {
	return r.pages[i/pageRows][i%pageRows*r.width:][:r.width]
}

func rotate(x, cos, sin []float32) {
	n := len(cos)
	for i, c := range cos {
		a, b, s := x[i], x[i+n], sin[i]
		x[i], x[i+n] = a*c-b*s, b*c+a*s
	}
}

func (t *attention) step(m *model) {
	c := m.c
	d, group := c.HeadDim, c.Heads/c.KVHeads
	key, value := t.keys.add(), t.values.add()
	m.prods = append(m.prods[:0], prod{&t.q, m.in, m.q}, prod{&t.k, m.in, key},
		prod{&t.v, m.in, value})
	if !c.plain {
		m.prods = append(m.prods, prod{&t.index, m.in, m.iq})
	}
	mulAll(m.prods...)
	for i := 0; i < len(key); i += d {
		rmsNorm(key[i:i+d], key[i:i+d], t.normK, c.Eps)
		rotate(key[i:i+d], m.cos, m.sin)
	}
	for h := range c.Heads { // m.q holds each head's query, then its output gate
		q := m.q[2*h*d:][:d]
		rmsNorm(q, q, t.normQ, c.Eps)
		rotate(q, m.cos, m.sin)
	}
	t.choose(m)

	// Token by token for the scores, and a small tile at a time for the sums, so that the heads that
	// share a key or value find it in the cache.
	n, scale := len(m.chosen), float32(1/math.Sqrt(float64(d)))
	m.attnWeights = slices.Grow(m.attnWeights[:0], c.Heads*n)
	weights := m.attnWeights[:c.Heads*n]
	const chunk, width = 64, 32
	par((n+chunk-1)/chunk, func(j int) {
		for i := j * chunk; i < min((j+1)*chunk, n); i++ {
			key := t.keys.at(m.chosen[i])
			for h := range c.Heads {
				weights[h*n+i] = dot(m.q[2*h*d:][:d], key[h/group*d:][:d]) * scale
			}
		}
	})
	par(c.Heads, func(h int) { softmax(weights[h*n:][:n]) })
	pieces := (d + width - 1) / width
	par(c.KVHeads*pieces, func(j int) {
		kv, from := j/pieces, j%pieces*width
		size := min(width, d-from)
		var near [chunk * width]float32 // the values in reach, side by side
		var sum [width]float32
		for first := 0; first < n; first += chunk {
			some := m.chosen[first:min(first+chunk, n)]
			for i, at := range some {
				copy(near[i*width:][:size], t.values.at(at)[kv*d+from:])
			}
			for h := kv * group; h < (kv+1)*group; h++ {
				out := m.attnOut.f[h*d+from:][:size]
				if first == 0 {
					clear(out)
				}
				copy(sum[:], out)
				sumRows32(&sum, &near[0], &weights[h*n+first], len(some))
				copy(out, sum[:])
			}
		}
	})
	for h := range c.Heads {
		gate, out := m.q[(2*h+1)*d:][:d], m.attnOut.f[h*d:][:d]
		sigmoid(gate)
		mul(out, out, gate, 1)
	}
	m.attnOut.quantize()
	t.o.mul(m.attnOut, m.out)
}

// choose sets m.chosen to the tokens to look at, and adds the current one to the index.
func (t *attention) choose(m *model) {
	c := m.c
	d, count := c.IndexDim, t.keys.n
	if c.plain {
		m.chosen = m.chosen[:0]
		for i := range count {
			m.chosen = append(m.chosen, i)
		}
		return
	}
	if (count-1)%c.Block == 0 {
		clear(t.filling)
		copy(t.cos, m.cos)
		copy(t.sin, m.sin)
	}
	axpy(t.filling, m.iq[c.IndexHeads*d:], 1/float32(c.Block))
	if count%c.Block == 0 {
		b := t.blocks.add()
		rmsNorm(b, t.filling, t.normIK, c.Eps)
		rotate(b, t.cos, t.sin)
	}

	m.chosen = m.chosen[:0]
	take := func(block int) {
		for i := range c.Block {
			m.chosen = append(m.chosen, block*c.Block+i)
		}
	}
	if keep := c.Budget / c.Block; t.blocks.n <= keep {
		for b := range t.blocks.n {
			take(b)
		}
	} else {
		for h := range c.IndexHeads {
			q := m.iq[h*d:][:d]
			rmsNorm(q, q, t.normIQ, c.Eps)
			rotate(q, m.cos, m.sin)
		}
		for len(t.scores) < t.blocks.n {
			t.scores, t.sorted = append(t.scores, 0), append(t.sorted, 0)
		}
		par(len(t.blocks.pages), func(p int) { // the reference's 1/sqrt(d) changes no choice
			for b := p * pageRows; b < min((p+1)*pageRows, t.blocks.n); b++ {
				var sum float32
				for h := range c.IndexHeads {
					sum += max(dot(m.iq[h*d:][:d], t.blocks.at(b)), 0)
				}
				t.scores[b] = sum
			}
		})
		copy(t.sorted, t.scores)
		least := kthLargest(t.sorted, keep)
		ties := keep
		for _, s := range t.scores {
			if s > least {
				ties--
			}
		}
		for b, s := range t.scores {
			if s > least {
				take(b)
			} else if s == least && ties > 0 {
				take(b)
				ties--
			}
		}
	}
	for i := count - count%c.Block; i < count; i++ {
		m.chosen = append(m.chosen, i)
	}
}

// kthLargest finds the k-th largest value (from 1) by quickselect, reordering x.
func kthLargest(x []float32, k int) float32 {
	lo, hi := 0, len(x)-1
	for lo < hi {
		pivot := x[(lo+hi)/2]
		i, j := lo, hi
		for i <= j {
			for x[i] > pivot {
				i++
			}
			for x[j] < pivot {
				j--
			}
			if i <= j {
				x[i], x[j] = x[j], x[i]
				i++
				j--
			}
		}
		if k-1 <= j {
			hi = j
		} else if k-1 >= i {
			lo = i
		} else {
			break
		}
	}
	return x[k-1]
}
