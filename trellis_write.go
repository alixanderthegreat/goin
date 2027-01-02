package main

import (
	"encoding/binary"
	"math"
)

// trellisWriter finds the bits of a tile whose weights come nearest to given ones: by Viterbi's search, over every ring of windows. What it
// carries from one pair to the next is the lowest sum of squared errors for every state, which is the bits that the next window shares with
// this one.
type trellisWriter struct {
	rate   int
	pairs  *[1 << 16][2]float32
	before []float32 // for every state, the least error so far
	now    []float32
	back   [trellisPairs][]uint16 // for every state after a pair, the bits that its window drops
}

const trellisPairs = trellisTile * trellisTile / 2

func newTrellisWriter(rate int) *trellisWriter {
	w := &trellisWriter{rate: rate, pairs: codeOf(rate).windows()}
	states := 1 << (16 - rate/8) // the most: where the next window has the fewest new bits
	w.before, w.now = make([]float32, states), make([]float32, states)
	for i := range w.back {
		w.back[i] = make([]uint16, states)
	}
	return w
}

// fresh is how many new bits window j has.
func (w *trellisWriter) fresh(j int) int {
	j %= trellisPairs
	return (j+1)*w.rate/8 - j*w.rate/8
}

// pairAt is where the weights of window j are in a tile: the first of its two inputs, and the output.
func pairAt(j int) (in, out int) { return j/4%4*2 + j%2*8, j/16 + j%4/2*8 }

// write sets data to the nearest tile to want, and got to its weights. The bits are a ring, so the search goes around twice: first from half
// a turn before the end to half a turn after it, which settles the state there, and then once around from that state to itself.
func (w *trellisWriter) write(want *trellisWeights, data []byte, got *trellisWeights) {
	state := w.search(want, trellisPairs/2, -1)
	w.search(want, 0, state)
	clear(data)
	for j := trellisPairs - 1; j >= 0; j-- {
		window := w.window(j, state)
		in, out := pairAt(j)
		got[in][out], got[in+1][out] = w.pairs[window][0], w.pairs[window][1]
		k, end := w.fresh(j), (j+1)*w.rate/8
		for b := range k {
			at := end - 1 - b
			word := data[at/32*4:]
			binary.LittleEndian.PutUint32(word, binary.LittleEndian.Uint32(word)|window>>b&1<<(31-at%32))
		}
		state = int(window >> k)
	}
}

// window gives pair j's window from the state after it.
func (w *trellisWriter) window(j, state int) uint32 {
	return uint32(w.back[j][state])<<(16-w.fresh(j+1)) | uint32(state)
}

// search goes around the ring once, from pair first on. It starts from the given state, or if that is -1 from any, and gives the state in
// front of pair 0 on the best way.
func (w *trellisWriter) search(want *trellisWeights, first, start int) int {
	before, now := w.before, w.now
	for i := range before {
		before[i] = 0
		if start >= 0 && i != start {
			before[i] = math.MaxFloat32
		}
	}
	for step := range trellisPairs {
		j := (first + step) % trellisPairs
		in, out := pairAt(j)
		w.step(j, want[in][out], want[in+1][out], before, now)
		before, now = now, before
	}
	if start >= 0 {
		return start
	}
	best := 0
	for i, v := range before[:1<<(16-w.fresh(first))] {
		if v < before[best] {
			best = i
		}
	}
	for j := first - 1 + trellisPairs; j >= trellisPairs; j-- {
		best = int(w.window(j%trellisPairs, best) >> w.fresh(j))
	}
	return best
}

// step adds pair j, which should be x and y. Windows with the same last bits lead to the same state, and the best of them stays: the first, if
// there are equals.
func (w *trellisWriter) step(j int, x, y float32, before, now []float32) {
	keeps, k := 16-w.fresh(j+1), w.fresh(j)
	now, back := now[:1<<keeps], w.back[j][:1<<keeps]
	hop, tops := 1<<(keeps-k), 1<<(16-keeps) // from one top to the next, the window comes from a state hop further
	if 1<<k < seekStep {
		w.stepSlow(keeps, k, x, y, before, now, back)
		return
	}
	table := codeOf(w.rate).table(keeps)
	for i := 0; i < len(now); i += seekStep {
		a := seekArgs{table: &table[2*i*tops], before: &before[i>>k], least: &now[i], drops: &back[i], hop: 4 * hop, tops: tops, x: x, y: y}
		if wide512 { // called by name, or a would be on the heap
			seek16(&a)
		} else {
			seek8(&a)
		}
	}
}

// stepSlow is step for the rates below 40, where a state has too few windows in a row for seek8.
func (w *trellisWriter) stepSlow(keeps, k int, x, y float32, before, now []float32, back []uint16) {
	for i := range now {
		now[i] = math.MaxFloat32
	}
	for window, p := range w.pairs {
		i := window & (len(now) - 1)
		a, b := p[0]-x, p[1]-y
		if e := before[window>>k] + a*a + b*b; e < now[i] {
			now[i], back[i] = e, uint16(window>>keeps)
		}
	}
}

const seekStep = 32 // the states that seek8 takes at once

// table gives the windows in the order that seek8 reads them in, where a state has so many bits: for every 32 states, by top, the first weights
// of 16, their second ones, and both of the other 16. So the best of 32 states stay in registers over all tops.
func (c *trellisCode) table(keeps int) []float32 {
	t := &c.tables[keeps]
	t.once.Do(func() {
		pairs := c.windows()
		t.values = make([]float32, 0, 2*len(pairs))
		for first := 0; first < 1<<keeps; first += seekStep {
			for top := range 1 << (16 - keeps) {
				for half := first; half < first+seekStep; half += seekStep / 2 {
					some := pairs[top<<keeps+half:][:seekStep/2]
					for k := range 2 {
						for _, p := range some {
							t.values = append(t.values, p[k])
						}
					}
				}
			}
		}
	})
	return t.values
}

// seekArgs is what seek8 and seek16 take, in their order. hop is in bytes.
type seekArgs struct {
	table, before, least *float32
	drops                *uint16
	hop, tops            int
	x, y                 float32
}

//go:noescape
func seek8(a *seekArgs)

//go:noescape
func seek16(a *seekArgs)
