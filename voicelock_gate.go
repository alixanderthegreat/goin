package main

import "math"

const (
	gatePiece  = soundRate / 10 // samples that are judged together
	gateLead   = 2              // pieces that pass before the one that opened it, so that a word keeps its beginning
	gateHang   = 6              // and that it stays open for: words trail off
	gateAgain  = 15             // and that it may go on after that as softly as before: a pause to think
	gateOpens  = 0.355          // the share of the loudness that the lock must leave for the voice to be there: -9 dB
	gateStays  = 0.2            // and to go on: -14 dB
	gateSure   = 0.89           // from this share on nobody else speaks: -1 dB
	gateLoud   = 0.45           // how loud it must be beside the voice's usual loudness,
	gateQuiet  = 0.3            // and to go on
	gateLevel  = 0.003          // less is an empty room
	gateSpeech = 0.004
	gateKnows  = 20 // the pieces of the voice alone that its usual loudness is the mean of, to begin with
	gateLow    = 20 // Hz: no voice is near it, and the lock hears the rest as it is used to
)

// onlyVoice lets one person's voice through, and makes everything else silent. The lock only turns others down, by 10 to 40 dB, and a
// model that listens for speech would still answer them. So a gate behind it opens for the voice. It knows that by how much the lock took
// away, which is nearly nothing from the voice and a lot from anybody else, and by how loud the voice usually is.
type onlyVoice struct {
	low     lowCut
	lock    *lockStream
	in, out []float32 // as it came, and as the lock left it, as far as neither was judged

	pieces         [][]float32 // that wait behind the lead
	before, behind float64     // the energy of the last piece, as it came and as it was left
	usual          float64     // the voice's loudness
	sure           int         // pieces of it alone, as far as gateKnows
	left           int         // pieces that it stays open for
	again          int         // pieces in which it may go on softly
	at             int         // pieces judged
}

// letIn is a piece of the sound that goes on to the model.
type letIn struct {
	sound        []float32
	began, ended bool // the voice, with this piece
	ms           int  // where that is in the sound
}

func newOnlyVoice(v *voiceLock, voice *lockedVoice) *onlyVoice {
	return &onlyVoice{lock: v.stream(voice)}
}

func (o *onlyVoice) add(x []float32) (all []letIn) {
	x = o.low.add(x)
	o.in = append(o.in, x...)
	o.out = append(o.out, o.lock.add(x)...)
	for len(o.out) >= gatePiece {
		all = append(all, o.judge(o.in[:gatePiece], append([]float32(nil), o.out[:gatePiece]...)))
		o.in, o.out = append([]float32(nil), o.in[gatePiece:]...), append([]float32(nil), o.out[gatePiece:]...)
	}
	return all
}

func (o *onlyVoice) judge(in, out []float32) letIn {
	came, stayed := float64(dot(in, in)), float64(dot(out, out))
	share := math.Sqrt((stayed + o.behind) / max(came+o.before, 1e-9))
	loud := math.Sqrt((stayed + o.behind) / (2 * gatePiece))
	o.before, o.behind = came, stayed
	if share > gateSure && loud > gateSpeech {
		now := loud
		if o.sure < gateKnows {
			o.sure++ // the mean of all: the first piece is the beginning of a word, and soft
		} else {
			now = min(loud, 2*o.usual) // they move and tire, and a bang is short
		}
		o.usual += (now - o.usual) / float64(o.sure)
	}
	open := o.left > 0
	least, level := gateOpens, gateLoud
	if open {
		least, level = gateStays, gateQuiet
	} else if o.again > 0 && share > gateSure {
		level = gateQuiet
	}
	if share > least && loud > max(gateLevel, level*o.usual) {
		o.left = gateHang + gateLead
	} else if open {
		o.left--
	}
	if o.left > 0 {
		o.again = gateAgain
	} else if o.again > 0 {
		o.again--
	}
	h := letIn{sound: make([]float32, gatePiece), ms: o.at * 1000 * gatePiece / soundRate}
	h.began, h.ended = !open && o.left > 0, open && o.left == 0
	o.at++
	if o.pieces = append(o.pieces, out); len(o.pieces) > gateLead {
		if o.left > 0 {
			h.sound = o.pieces[0]
		}
		o.pieces = o.pieces[1:]
	}
	return h
}

// lowCut takes away what is below every voice, second order. A microphone may add a constant to its sound, which nobody hears. The lock
// takes that away too, and it would count as somebody else.
type lowCut struct {
	x1, x2, y1, y2 float64
	begun          bool
}

func (c *lowCut) add(in []float32) []float32 {
	w := math.Tan(math.Pi * gateLow / soundRate)
	n := 1 / (1 + math.Sqrt2*w + w*w)
	a1, a2 := 2*(w*w-1)*n, (1-math.Sqrt2*w+w*w)*n
	if !c.begun && len(in) > 0 { // the constant may have been there all the time
		c.x1, c.x2, c.begun = float64(in[0]), float64(in[0]), true
	}
	out := make([]float32, len(in))
	for i, v := range in {
		x := float64(v)
		y := n*(x-2*c.x1+c.x2) - a1*c.y1 - a2*c.y2
		c.x1, c.x2, c.y1, c.y2 = x, c.x1, y, c.y1
		out[i] = float32(y)
	}
	return out
}
