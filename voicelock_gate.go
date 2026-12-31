package main

import "math"

const (
	gatePiece  = soundRate / 10 // samples that are judged together
	gateLead   = 2              // pieces that pass before the one that opened it, so that a word keeps its beginning
	gateHang   = 6              // and that it stays open for: words trail off
	gateOpens  = 0.355          // the share of the loudness that the lock must leave for the voice to be there: -9 dB
	gateStays  = 0.2            // and to go on: -14 dB
	gateSure   = 0.89           // from this share on nobody else speaks: -1 dB
	gateLoud   = 0.45           // how loud it must be beside the voice's usual loudness,
	gateQuiet  = 0.3            // and to go on
	gateLevel  = 0.003          // less is an empty room
	gateSpeech = 0.004
)

// onlyVoice lets one person's voice through, and makes everything else silent. The lock only turns others down, by 10 to 40 dB, and a
// model that listens for speech would still answer them. So a gate behind it opens for the voice. It knows that by how much the lock took
// away, which is nearly nothing from the voice and a lot from anybody else, and by how loud the voice usually is.
type onlyVoice struct {
	lock    *lockStream
	in, out []float32 // as it came, and as the lock left it, as far as neither was judged

	pieces         [][]float32 // that wait behind the lead
	before, behind float64     // the energy of the last piece, as it came and as it was left
	usual          float64     // the voice's loudness
	left           int         // pieces that it stays open for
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
		if o.usual == 0 {
			o.usual = loud
		}
		o.usual += (min(loud, 2*o.usual) - o.usual) / 20 // they move and tire, and a bang is short
	}
	open := o.left > 0
	least, level := gateOpens, gateLoud
	if open {
		least, level = gateStays, gateQuiet
	}
	if share > least && loud > max(gateLevel, level*o.usual) {
		o.left = gateHang + gateLead
	} else if open {
		o.left--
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
