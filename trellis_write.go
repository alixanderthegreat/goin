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
	flat   *[2][1 << 16]float32 // the same by halves
	before []float32            // for every state, the least error so far
	now    []float32
	back   [trellisPairs][]uint16 // for every state after a pair, the bits that its window drops
}

const trellisPairs = trellisTile * trellisTile / 2

func newTrellisWriter(rate int) *trellisWriter {
	w := &trellisWriter{rate: rate, pairs: codeOf(rate).windows(), flat: codeOf(rate).flat}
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

// step adds pair j, which should be x and y. Windows with the same last bits lead to the same state, and the best of them stays.
func (w *trellisWriter) step(j int, x, y float32, before, now []float32) {
	keeps, k := 16-w.fresh(j+1), w.fresh(j)
	now, back := now[:1<<keeps], w.back[j][:1<<keeps]
	for i := range now {
		now[i] = math.MaxFloat32
	}
	run := 1 << k // windows in a row that come from one state
	for top := range 1 << (16 - keeps) {
		first := top << keeps
		seekRow8(&seekRow{xs: &w.flat[0][first], ys: &w.flat[1][first], before: &before[first>>k], least: &now[0], drops: &back[0],
			run: run, runs: len(now) / run, x: x, y: y, top: uint16(top)})
	}
}

// seekRow is what seekRow8 takes, in its order.
type seekRow struct {
	xs, ys, before, least *float32
	drops                 *uint16
	run, runs             int
	x, y                  float32
	top                   uint16
}

//go:noescape
func seekRow8(a *seekRow)
