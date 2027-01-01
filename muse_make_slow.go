package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"
)

// muse_make_slow.go: muse_make.go's work on the processor alone, for a machine without a card, or one whose cards have other work. What the
// tokens are between two layers is in a file, so that it needs little memory and goes on where it stopped.

// statesPath is what goes into a layer.
func (k *museMaker) statesPath(layer int) string {
	return filepath.Join(k.dir, fmt.Sprintf("into-%03d", layer))
}

// runSlow is run without a card, from the first unfinished layer to the last.
func (k *museMaker) runSlow(ids []int, limit time.Duration) (done bool, err error) {
	start, first, last := time.Now(), -1, -1
	for i := range k.c.Layers {
		if !k.finished(i) {
			if last = i; first < 0 {
				first = i
			}
		}
	}
	if last < 0 {
		return true, nil
	}
	at := 0
	for i := 1; i <= first; i++ {
		if _, err := os.Stat(k.statesPath(i)); err == nil {
			at = i
		}
	}
	for i := at; i <= last; i++ {
		if limit > 0 && time.Since(start) > limit && !k.finished(i) {
			fmt.Printf("stopped before layer %d: the same command goes on from there\n", i)
			return false, nil
		}
		begun := time.Now()
		if err := k.feedSlow(i, ids, !k.finished(i)); err != nil {
			return false, fmt.Errorf("layer %d: %w", i, err)
		}
		if fed := time.Since(begun); !k.finished(i) {
			said, err := k.layer(i)
			if err != nil {
				return false, fmt.Errorf("layer %d: %w", i, err)
			}
			fmt.Printf("layer %d in %.0f s (%.0f s for the inputs):%s\n", i, time.Since(begun).Seconds(), fed.Seconds(), said)
		}
		if i > 0 {
			if err := os.Remove(k.statesPath(i)); err != nil {
				return false, err
			}
		}
	}
	return true, os.Remove(k.statesPath(last + 1))
}

// feedSlow takes the tokens through a layer, text by text, from its file to the next one's.
func (k *museMaker) feedSlow(layer int, ids []int, count bool) (err error) {
	c := k.c
	var in *os.File
	if layer > 0 {
		if in, err = os.Open(k.statesPath(layer)); err != nil {
			return err
		}
		defer in.Close()
	}
	out, err := os.Create(k.statesPath(layer+1) + ".new")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, out.Close()) }()
	k.sums = map[string]*gram{}
	if count {
		for _, w := range c.matrices() {
			if k.sums[w.inputs] == nil {
				k.sums[w.inputs] = &gram{n: w.cols, sum: make([]float32, w.cols*w.cols)}
			}
		}
	}
	b := make([]byte, 4*k.segment*c.Hidden)
	x := make([]float32, k.segment*c.Hidden)
	for at := 0; at < len(ids); at += k.segment {
		if in == nil {
			par(k.segment, func(i int) {
				row := x[i*c.Hidden:][:c.Hidden]
				k.teacher.embed.row(ids[at+i], row)
				rmsNorm(row, row, k.teacher.ones[:c.Hidden], c.Eps)
			})
		} else {
			if _, err := in.ReadAt(b, int64(4*at*c.Hidden)); err != nil {
				return err
			}
			par(k.segment, func(i int) {
				for j := i * c.Hidden; j < (i+1)*c.Hidden; j++ {
					x[j] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*j:]))
				}
			})
		}
		k.teacher.layerOver(&k.teacher.layers[layer], x, func(inputs string, x []float32) {
			if count {
				k.sums[inputs].add(x)
			}
		})
		par(k.segment, func(i int) {
			for j := i * c.Hidden; j < (i+1)*c.Hidden; j++ {
				binary.LittleEndian.PutUint32(b[4*j:], math.Float32bits(x[j]))
			}
		})
		if _, err := out.Write(b); err != nil {
			return err
		}
	}
	for _, g := range k.sums {
		g.whole()
	}
	return errors.Join(out.Sync(), os.Rename(out.Name(), k.statesPath(layer+1)))
}

// layerOver takes a whole text through a layer: a row of x for each token, from the first on. seen gets what the matrices do.
func (m *muse) layerOver(y *museLayer, x []float32, seen func(inputs string, x []float32)) {
	c := m.c
	n := len(x) / c.Hidden
	norm := func(x, scale []float32, eps float64) []float32 {
		z, wide := make([]float32, len(x)), len(scale)
		par(n, func(i int) { rmsNorm(z[i*wide:][:wide], x[i*wide:][:wide], scale, eps) })
		return z
	}
	add := func(z []float32) {
		par(n, func(i int) { axpy(x[i*c.Hidden:][:c.Hidden], z[i*c.Hidden:][:c.Hidden], 1) })
	}
	in := norm(x, y.before, c.Eps)
	seen("in", in)
	attn := m.attendOver(y, in, n)
	seen("out", attn)
	add(norm(y.o.times(attn), y.after, c.PostEps))

	in = norm(x, y.beforeInner, c.Eps)
	seen("pair", in)
	open, up := y.open.times(in), y.up.times(in)
	par(n, func(i int) {
		row := open[i*c.Inner:][:c.Inner]
		silu(row)
		mul(row, row, up[i*c.Inner:][:c.Inner], 1)
	})
	seen("down", open)
	add(norm(y.down.times(open), y.afterDown, c.PostEps))
}

// attendOver is attend for all n tokens of a text, up to the product with o.
func (m *muse) attendOver(y *museLayer, in []float32, n int) []float32 {
	c, d := m.c, m.c.HeadDim
	heads, shared, one := c.Heads*d, c.KVHeads*d, m.ones[:d]
	q, k, v, gate := y.q.times(in), y.k.times(in), y.v.times(in), y.gate.times(in)
	par(n, func(i int) {
		cos, sin := make([]float32, d/2), make([]float32, d/2)
		for j, f := range m.freq {
			s, co := math.Sincos(float64(float32(i) * f))
			sin[j], cos[j] = float32(s), float32(co)
		}
		for at := i * shared; at < (i+1)*shared; at += d {
			key := k[at:][:d]
			rmsNorm(key, key, one, c.Eps)
			if y.turns {
				rotate(key, cos, sin)
			}
		}
		for at := i * heads; at < (i+1)*heads; at += d {
			ask := q[at:][:d]
			rmsNorm(ask, ask, one, c.Eps)
			mul(ask, ask, one, float32(c.QueryScale))
			if y.turns {
				rotate(ask, cos, sin)
			}
		}
		sigmoid(gate[i*heads:][:heads])
	})
	out, scale := make([]float32, n*heads), float32(1/math.Sqrt(float64(d)))
	par(c.Heads, func(h int) {
		// The head's keys and values by themselves, so that they stay near.
		at, keys, values := h/(c.Heads/c.KVHeads)*d, make([]float32, n*d), make([]float32, n*d)
		for i := range n {
			copy(keys[i*d:][:d], k[i*shared+at:])
			copy(values[i*d:][:d], v[i*shared+at:])
		}
		all := make([]float32, n)
		for i := range n {
			first := 0
			if y.window > 0 {
				first = max(0, i+1-y.window)
			}
			ask, to, weights := q[i*heads+h*d:][:d], out[i*heads+h*d:][:d], all[first:i+1]
			for j := range weights {
				weights[j] = dot(ask, keys[(first+j)*d:][:d]) * scale
			}
			softmax(weights)
			for j, w := range weights {
				axpy(to, values[(first+j)*d:][:d], w)
			}
			mul(to, to, gate[i*heads+h*d:][:d], 1)
		}
	})
	return out
}
