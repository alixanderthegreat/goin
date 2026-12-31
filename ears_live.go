package main

import (
	"fmt"
	"io"

	"github.com/alixanderthegreat/goin/cuda"
)

const (
	liveSecond = soundRate
	liveFrames = liveSecond / melHop
	liveBeside = 2                                  // frames to each side of a second, which its first and last places look at
	liveFirst  = liveSecond + (liveBeside+1)*melHop // samples for the first second, so that the frames after it are known
	liveBefore = liveSecond * 35 / 1000             // silence before the first
	liveKept   = windowSound                        // samples that the loudness is measured in, at most,
	liveGone   = windowSound / 3                    // and how many go when there are more
	liveSure   = 5 * soundRate                      // from so many on it is
	livePlaces = windowFrames/2 - earsChunk - 1     // the ears start anew after these
)

// hearing is where the ears are in a live sound, of which they hear a second at a time and remember up to 29 before it.
type hearing struct {
	waiting []float32 // samples to come
	kept    []float32 // and those before
	gone    int       // frames before kept
	made    int       // frames heard
	at      int       // places remembered
}

// stay makes room to hear one live sound beside the others.
func (e *ears) stay() error {
	n, rows := e.c.Hidden, e.c.Frames
	return e.g.d.Do(func() error {
		e.live = nil
		live := make([]whisperAttention, len(e.enc))
		for i := range e.enc {
			live[i] = e.enc[i].self
			live[i].keys, live[i].value = e.g.alloc(rows*n), e.g.alloc(rows*n)
		}
		if e.g.err == nil {
			e.live = live
		}
		return e.g.err
	})
}

// frames gives the spectrum of the next second and the frames beside it, as the reference's StreamingMelProcessorExact does.
func (h *hearing) frames(second []float32, mels int) (x []float32, frames int) {
	if h.made == 0 {
		h.waiting = make([]float32, liveBefore)
	}
	h.waiting = append(h.waiting, second...)
	n := liveSecond
	if h.made == 0 {
		n = liveFirst
	}
	h.kept, h.waiting = append(h.kept, h.waiting[:n]...), h.waiting[n:]
	if len(h.kept) >= liveKept {
		h.kept, h.gone = append([]float32(nil), h.kept[liveGone:]...), h.gone+liveGone/melHop
	}
	all, whole := rawMels(h.kept, len(h.kept), mels)
	low := float32(-10)
	if len(h.kept) >= liveSure {
		for _, v := range all {
			low = max(low, v-8)
		}
	}
	scaleMels(all, low)
	from, to := max(0, h.made-liveBeside)-h.gone, h.made+liveFrames+liveBeside-h.gone
	h.made += liveFrames
	x = make([]float32, mels*(to-from))
	for m := range mels {
		copy(x[m*(to-from):], all[m*whole:][from:to])
	}
	return x, to - from
}

// listen gives a live sound's next second.
func (e *ears) listen(h *hearing, second []float32, on func(func() error) error) (*picture, error) {
	if len(second) != liveSecond {
		return nil, fmt.Errorf("%d samples of a live sound: want %d", len(second), liveSecond)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	first := h.made == 0
	mels, frames := h.frames(second, e.c.Mels)
	if h.at > livePlaces {
		h.at = 0
	}
	x, n := e.x, e.c.Hidden
	defer func() { e.x = x }()
	err := on(func() error {
		e.neighbours(mels, frames)
		if !first { // the place before is only there for the others
			e.x += cuda.Buf(4 * n)
		}
		e.add(e.spots+cuda.Buf(4*h.at*n), earsChunk)
		for i := range e.enc {
			e.look(&e.live[i], earsChunk, h.at, -1)
			e.think(&e.enc[i], earsChunk)
		}
		return e.g.s.Sync()
	})
	if err != nil {
		return nil, err
	}
	h.at += earsChunk
	p := &picture{rows: 1, cols: earsChunk / earsPool, sound: second}
	if p.vectors, err = e.tokens(earsChunk, on); err != nil {
		return nil, err
	}
	p.id = idOf(firstPicture, func(w io.Writer) { fmt.Fprintln(w, "live", h.made, p.vectors[:min(64, len(p.vectors))]) })
	return p, nil
}
