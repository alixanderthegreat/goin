package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sync"
)

// Whisper hears 30 s at a time, as the loudness of some bands of pitch (mels), 100 times a second.
const (
	soundRate    = 16000 // samples a second
	melSpan      = 400   // samples that a frame is made of
	melHop       = 160   // samples from one frame to the next
	melBins      = melSpan/2 + 1
	windowFrames = 3000
	windowSound  = windowFrames * melHop
)

// readWAV gives a WAV file's samples, from -1 to 1. Channels are averaged.
func readWAV(data []byte) ([]float32, error) {
	if len(data) < 12 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, errors.New("it isn't a WAV file")
	}
	const pcm, float, extensible = 1, 3, 0xfffe
	var kind, channels, bits int
	for data = data[12:]; len(data) >= 8; {
		name, size := string(data[:4]), int(binary.LittleEndian.Uint32(data[4:]))
		data = data[8:]
		// A recorder that was stopped, or that writes to a pipe, may leave the size wrong.
		body := data[:min(size, len(data))]
		switch name {
		case "fmt ":
			if len(body) < 16 {
				return nil, errors.New("its header is damaged")
			}
			kind, channels, bits = int(binary.LittleEndian.Uint16(body)), int(binary.LittleEndian.Uint16(body[2:])), int(binary.LittleEndian.Uint16(body[14:]))
			if kind == extensible && len(body) >= 26 {
				kind = int(binary.LittleEndian.Uint16(body[24:]))
			}
			if rate := binary.LittleEndian.Uint32(body[4:]); rate != soundRate {
				return nil, fmt.Errorf("it has %d samples a second, and only %d is supported", rate, soundRate)
			}
			if channels < 1 || channels > 64 || !(kind == pcm && bits == 16 || kind == float && bits == 32) {
				return nil, fmt.Errorf("%d channels of %d bits, format %d, aren't supported: only 16-bit whole numbers and 32-bit fractions are", channels, bits, kind)
			}
		case "data":
			if channels == 0 {
				return nil, errors.New("its header is missing")
			}
			each := channels * bits / 8
			x := make([]float32, len(body)/each)
			for i := range x {
				var sum float32
				for c := range channels {
					at := body[i*each+c*bits/8:]
					if kind == pcm {
						sum += float32(int16(binary.LittleEndian.Uint16(at))) / 32768
					} else {
						sum += math.Float32frombits(binary.LittleEndian.Uint32(at))
					}
				}
				if x[i] = sum / float32(channels); math.IsNaN(float64(x[i])) || math.IsInf(float64(x[i]), 0) {
					return nil, errors.New("a sample isn't a number")
				}
			}
			return x, nil
		}
		data = data[min(len(data), size+size&1):]
	}
	return nil, errors.New("it has no sound in it")
}

// melsOf gives the frames of a sound, [mels][frames], as transformers' WhisperFeatureExtractor does. One of up to a
// window is filled up with silence. A longer one keeps its length.
func melsOf(sound []float32, mels int) (x []float32, frames int) {
	x, frames = rawMels(sound, max(len(sound), windowSound), mels)
	scaleMels(x, slices.Max(x)-8)
	return x, frames
}

// scaleMels cuts off what is below low, and gives the rest the size the models know.
func scaleMels(x []float32, low float32) {
	for i, v := range x {
		x[i] = (max(v, low) + 4) / 4
	}
}

// rawMels gives the logarithms of n samples' frames. Silence follows the sound.
func rawMels(sound []float32, n, mels int) (x []float32, frames int) {
	const half = melSpan / 2
	padded := make([]float64, n+melSpan)
	for i, v := range sound {
		padded[half+i] = float64(v)
	}
	for i := 1; i <= half; i++ {
		padded[half-i], padded[half+n-1+i] = padded[half+i], padded[half+n-1-i]
	}
	bands, window := melBands(mels), make([]float64, melSpan)
	for i := range window {
		window[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/melSpan)
	}
	frames = n / melHop
	x = make([]float32, mels*frames)
	const some = 64
	par((frames+some-1)/some, func(part int) {
		in, out, power := make([]complex128, melSpan), make([]complex128, melSpan), make([]float64, melBins)
		for f := part * some; f < min((part+1)*some, frames); f++ {
			for i, w := range window {
				in[i] = complex(padded[f*melHop+i]*w, 0)
			}
			fourier(out, in, 1)
			for i := range power {
				a := cmplx.Abs(out[i])
				power[i] = a * a
			}
			for m, b := range bands {
				sum := 0.0
				for i, w := range b.w {
					sum += w * power[b.from+i]
				}
				x[m*frames+f] = float32(math.Log10(max(sum, 1e-10)))
			}
		}
	})
	return x, frames
}

// melWindow cuts the frames from at on out for the model, which wants a full window: zeros follow the last.
func melWindow(x []float32, frames, at int) []float32 {
	mels := len(x) / frames
	y := make([]float32, mels*windowFrames)
	for m := range mels {
		copy(y[m*windowFrames:][:windowFrames], x[m*frames+at:][:frames-at])
	}
	return y
}

// melBand is how much each frequency from one on counts to a mel.
type melBand struct {
	from int
	w    []float64
}

// melBands are triangles over Slaney's scale, of equal areas.
func melBands(mels int) []melBand {
	const top, line, bend, bendMel = soundRate / 2, 200.0 / 3, 1000.0, 15.0 // the scale is a line up to the bend, and then a logarithm
	step := math.Log(6.4) / 27
	hz := func(mel float64) float64 {
		if mel < bendMel {
			return mel * line
		}
		return bend * math.Exp(step*(mel-bendMel))
	}
	last := bendMel + math.Log(top/bend)/step
	edge := func(i int) float64 { return hz(last * float64(i) / float64(mels+1)) }
	all := make([]melBand, mels)
	for m := range all {
		low, mid, high := edge(m), edge(m+1), edge(m+2)
		b := &all[m]
		for i := range melBins {
			f := float64(i) * top / (melBins - 1)
			if w := min((f-low)/(mid-low), (high-f)/(high-mid)); w > 0 {
				if b.w == nil {
					b.from = i
				}
				b.w = append(b.w, w*2/(high-low))
			}
		}
	}
	return all
}

var turnsOnce = sync.OnceValue(func() []complex128 {
	t := make([]complex128, melSpan)
	for i := range t {
		t[i] = cmplx.Rect(1, -2*math.Pi*float64(i)/melSpan)
	}
	return t
})

// fourier sets out to the transform of every step-th value of in. The length divides melSpan and has no prime factor
// above 5.
func fourier(out, in []complex128, step int) {
	n := len(out)
	if n == 1 {
		out[0] = in[0]
		return
	}
	p := 2
	for n%p != 0 {
		p++
	}
	part, turns := n/p, turnsOnce()
	for i := range p {
		fourier(out[i*part:][:part], in[i*step:], step*p)
	}
	var old [5]complex128
	for k := range part {
		for i := range p {
			old[i] = out[i*part+k]
		}
		for j := range p {
			sum := old[0]
			for i := 1; i < p; i++ {
				sum += old[i] * turns[i*(k+j*part)*step%melSpan]
			}
			out[j*part+k] = sum
		}
	}
}

// The model writes something even for a stretch without sound, such as "Thank you.", and is sure of it. So the samples
// are looked at first. This follows goinfer.
//
// A piece of 30 ms is sound if it is louder than a floor: well below the loud pieces of the recording, so the hum of a
// room isn't sound, but not far above the background of the window, so a quiet voice beside a loud one is.
const (
	loudPiece  = soundRate * 30 / 1000
	loudRun    = 3    // pieces in a row that count: a click is shorter, a syllable isn't
	loudBelow  = 35.0 // dB from the loud pieces, the 95th percentile, down to the floor
	loudOver   = 10.0 // or from the window's background, its 10th percentile, up to it, if that is lower
	loudLeast  = -60.0
	loudNone   = -90.0 // below this a piece is no recording at all, and tells nothing about the background
	loudNear   = 20.0  // dB from the loud pieces: a window with nothing nearer is taken by itself
	loudEnough = 0.5   // seconds: a quiet window with less sound is passed over
)

// loudness is how loud each piece of a recording is, in dB.
type loudness struct {
	pieces []float64
	loud   float64
}

func newLoudness(sound []float32) *loudness {
	l := &loudness{}
	for p := range slices.Chunk(sound, loudPiece) {
		var sum, squares float64
		for _, v := range p {
			sum += float64(v)
			squares += float64(v) * float64(v)
		}
		n := float64(len(p))
		l.pieces = append(l.pieces, 10*math.Log10(max(squares/n-sum/n*sum/n, 1e-20)))
	}
	l.loud = slices.Sorted(slices.Values(l.pieces))[len(l.pieces)*95/100]
	return l
}

// heard is what a window holds.
type heard struct {
	skip    int     // frames to pass over, if there is no sound to speak of
	apart   bool    // it is much quieter than the rest. The model would repeat the text before it.
	quiet   bool    // all of it is below the recording's own floor
	seconds float64 // of sound
}

func (l *loudness) window(at, frames int) heard {
	first := min((at*melHop+loudPiece-1)/loudPiece, len(l.pieces))
	w := l.pieces[first:max(first, min((at+frames)*melHop/loudPiece, len(l.pieces)))]
	all := max(l.loud-loudBelow, loudLeast)
	floor := all
	back := slices.DeleteFunc(slices.Sorted(slices.Values(w)), func(v float64) bool { return v < loudNone })
	if len(back) > 0 {
		floor = max(min(floor, back[len(back)/10]+loudOver), loudLeast)
	}
	n, last := louder(w, floor)
	inAll, _ := louder(w, all)
	near, _ := louder(w, l.loud-loudNear)
	h := heard{apart: near == 0, quiet: inAll == 0, seconds: float64(n) * loudPiece / soundRate}
	if h.quiet && h.seconds < loudEnough {
		h.skip = frames
		if to := (first+last)*loudPiece/melHop - at; last >= 0 && to > 0 {
			h.skip = to
		}
	}
	return h
}

// louder counts the pieces over floor that are in runs, and gives the start of the last run, which may be a short one if
// w ends with it. It is -1 if there is none.
func louder(w []float64, floor float64) (n, last int) {
	last = -1
	run := 0
	for i, v := range w {
		if v <= floor {
			run = 0
			continue
		}
		if run++; run == loudRun {
			n, last = n+loudRun, i+1-run
		} else if run > loudRun {
			n++
		}
	}
	if run > 0 {
		last = len(w) - run
	}
	return n, last
}
