package main

import (
	"math"
	"math/rand/v2"
	"slices"
	"time"
)

// A live turn starts with a little silence, so that the sound model has something to look at. What it makes of that has a click where the
// words begin, which is faded out.
const (
	liveSilence = 4218 // the sound token of silence
	liveQuiet   = 3    // how many of them there are
	liveFlat    = 2    // the frames that are made silent
	liveSay     = 26   // sound tokens a second, of which the last isn't said
	liveFade    = 3 * voiceRate / 100
)

// liveVoice says a live conversation's turns, a second at a time.
type liveVoice struct {
	v      *voice
	name   string // of the one it speaks with
	open   bool   // in a turn, with v's lock
	fresh  bool   // its first second
	heard  *voiced
	tokens []int // to be heard yet
	flat   int   // frames to make silent
	made   int   // samples
	length time.Duration
}

// say gives the sound of the next words. ends tells whether the turn ends with them.
func (l *liveVoice) say(words []word, ends bool) (sound []float32, err error) {
	v := l.v
	if !l.open {
		v.mu.Lock()
		l.open, l.fresh, l.tokens, l.flat, l.made = true, true, slices.Repeat([]int{liveSilence}, liveQuiet), liveFlat, 0
		v.turn.at, v.turn.random = 0, rand.New(rand.NewPCG(rand.Uint64(), 0))
		if l.heard, err = v.sounder.begin(l.name, v.on); err != nil {
			return nil, err
		}
	}
	var ids []int
	var states []float32
	for _, w := range words {
		ids, states = append(ids, w.id), append(states, w.state...)
	}
	marks, least := []int{v.config.Start}, liveSay
	if ends {
		marks = []int{v.config.End, v.config.Start}
	}
	if v.turn.at+len(ids)+len(marks)+liveSay > talkRoom { // it goes on without what it said long ago
		v.turn.at = 0
	}
	if ends || l.fresh {
		least = 0
	}
	l.fresh = false
	x, err := v.talker.read(ids, states, marks, v.on)
	if err != nil {
		return nil, err
	}
	said, _, err := v.talker.say(v.turn, x, least, liveSay, 0.8, 1.05, v.on)
	if err != nil {
		return nil, err
	}
	l.tokens = append(l.tokens, said...)
	for len(l.tokens) >= talkUnit+soundAhead {
		x, err := l.make(l.tokens[:talkUnit+soundAhead], false)
		if err != nil {
			return nil, err
		}
		sound, l.tokens = append(sound, x...), l.tokens[talkUnit:]
	}
	if ends {
		x, err := l.make(l.tokens, true)
		if err != nil {
			return nil, err
		}
		sound = append(sound, x...)
		l.stop()
	}
	l.length += time.Duration(len(sound)) * time.Second / voiceRate
	return sound, nil
}

// stop ends a turn, wherever it is.
func (l *liveVoice) stop() {
	if l.open {
		l.open = false
		l.v.mu.Unlock()
	}
}

func (l *liveVoice) make(tokens []int, last bool) ([]float32, error) {
	var mels []float32
	if len(tokens) > 0 {
		var err error
		if mels, err = l.v.sounder.spectrum(l.heard, tokens, nil, last, l.v.on); err != nil {
			return nil, err
		}
	}
	l.flat -= flatten(mels, l.flat)
	x, err := l.v.sounder.hear(l.heard, mels, last, l.v.on)
	fadeSeam(x, l.made)
	l.made += len(x)
	return x, err
}

// flatten makes up to so many frames as quiet as each band ever is in mels, and gives how many it made so.
func flatten(mels []float32, frames int) int {
	frames = min(frames, len(mels)/soundBands)
	if frames == 0 {
		return 0
	}
	for b := range soundBands {
		low := mels[b]
		for i := b; i < len(mels); i += soundBands {
			low = min(low, mels[i])
		}
		for i := range frames {
			mels[i*soundBands+b] = low
		}
	}
	return frames
}

// fadeSeam dips the sound around where the silence at a turn's start meets its words. x starts at a sample of the turn.
func fadeSeam(x []float32, at int) {
	const seam = 2 * liveQuiet * soundHop
	for i := max(0, seam-liveFade-at); i < min(len(x), seam+liveFade-at); i++ {
		x[i] *= float32(0.5 - 0.5*math.Cos(math.Pi*math.Abs(float64(at+i-seam))/liveFade))
	}
}
