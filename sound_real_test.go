package main

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func readFloats(t *testing.T, path string) []float32 {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, len(data)/4)
	for i := range x {
		x[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
	}
	return x
}

// offBy gives how far two signals are from each other, relative to the second one.
func offBy(x, y []float32) float64 {
	off, all := 0.0, 0.0
	for i, v := range y {
		off += math.Pow(float64(x[i]-v), 2)
		all += float64(v) * float64(v)
	}
	return math.Sqrt(off / all)
}

// binsOf gives how loud every bin of the spectrum is, whatever its phase, in pieces of 40 ms.
func binsOf(x []float32) []float32 {
	const size = 960
	rows := len(x) / size
	y := make([]float32, rows*size/2)
	par(rows, func(t int) {
		for k := range size / 2 {
			re, im := 0.0, 0.0
			for i, v := range x[t*size:][:size] {
				sin, cos := math.Sincos(2 * math.Pi * float64(i*k%size) / size)
				w := float64(v) * (0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/size))
				re, im = re+w*cos, im+w*sin
			}
			y[t*size/2+k] = float32(math.Hypot(re, im))
		}
	})
	return y
}

// TestSounderReal says what tools/sound_pack.py had the makers' code say, with the same noise.
func TestSounderReal(t *testing.T) {
	dir := os.Getenv("GOIN_TEST_SOUND")
	if dir == "" {
		t.Skip("GOIN_TEST_SOUND names no sound model")
	}
	g := openBoard(t, card(t))
	start := time.Now()
	s, err := loadSounder(dir, "", g, soundSteps)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("ready in %v, a sample of %d frames", time.Since(start).Round(time.Millisecond), s.most)
	copy(s.noise, readFloats(t, filepath.Join(dir, "noise.f32")))
	s.hiss = readFloats(t, filepath.Join(dir, "hum.f32"))
	if err := s.listen(s.voices[defaultVoice], g.d.Do); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "said.i32"))
	if err != nil {
		t.Fatal(err)
	}
	said := make([]int, len(data)/4)
	for i := range said {
		said[i] = int(binary.LittleEndian.Uint32(data[4*i:]))
	}
	// The vocoder by itself, in pieces of any size.
	wantMels, wantSound := readFloats(t, filepath.Join(dir, "mels.f32")), readFloats(t, filepath.Join(dir, "sound.f32"))[8*soundHop:]
	alone, sound := &voiced{}, []float32(nil)
	for rest := wantMels; len(rest) > 0; {
		n := min(len(rest), 37*soundBands)
		x, err := s.hear(alone, rest[:n], n == len(rest), g.d.Do)
		if err != nil {
			t.Fatal(err)
		}
		sound, rest = append(sound, x...), rest[n:]
	}
	if len(sound) != len(wantSound) {
		t.Fatalf("%d samples, want %d", len(sound), len(wantSound))
	}
	off := offBy(sound, wantSound)
	t.Logf("the vocoder is off by %.5f, its loudness by %.5f", off, offBy(binsOf(sound), binsOf(wantSound)))
	if !(off < 0.01) {
		t.Error("the vocoder is too far from the reference")
	}

	turn, err := s.begin(defaultVoice, g.d.Do)
	if err != nil {
		t.Fatal(err)
	}
	atMel, atSound := 0, 0
	var all []float32
	for at := 0; at < len(said); at += talkUnit {
		last := at+talkUnit+soundAhead >= len(said)
		part := said[at:min(len(said), at+talkUnit+soundAhead)]
		b := time.Now()
		mels, err := s.spectrum(turn, part, nil, last, g.d.Do)
		if err != nil {
			t.Fatal(err)
		}
		flow := time.Since(b)
		sound, err := s.hear(turn, mels, last, g.d.Do)
		if err != nil {
			t.Fatal(err)
		}
		// A difference in the pitch that can't be heard moves the hum, and with it the samples, so only their loudness is compared. After
		// three pieces goin still remembers all of the voice's sample, and the makers' code no longer does.
		far, off := offBy(mels, wantMels[atMel:][:len(mels)]), offBy(binsOf(sound), binsOf(wantSound[atSound:][:len(sound)]))
		t.Logf("%d tokens: the flow took %v, all %v; the spectrum is off by %.4f, the loudness by %.4f", len(part), flow.Round(time.Millisecond),
			time.Since(b).Round(time.Millisecond), far, off)
		if at < 3*talkUnit && !(far < 0.005 && off < 0.2) {
			t.Error("too far from the reference")
		}
		all = append(all, sound...)
		atMel, atSound = atMel+len(mels), atSound+len(sound)
		if last {
			break
		}
	}
	if path := os.Getenv("GOIN_TEST_SOUND_OUT"); path != "" {
		data := make([]byte, 0, 4*len(all))
		for _, x := range all {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(x))
		}
		write(t, path, data)
	}
	if atMel != len(wantMels) || atSound != len(wantSound) {
		t.Errorf("%d values of spectrum and %d samples, want %d and %d", atMel, atSound, len(wantMels), len(wantSound))
	}
}

// TestVoicesReal says the same in every voice of the folder GOIN_TEST_SOUND_VOICES, writes it there, and checks that the first one is the
// same after the others.
func TestVoicesReal(t *testing.T) {
	dir, voices := os.Getenv("GOIN_TEST_SOUND"), os.Getenv("GOIN_TEST_SOUND_VOICES")
	if dir == "" || voices == "" {
		t.Skip("GOIN_TEST_SOUND and GOIN_TEST_SOUND_VOICES name no voices")
	}
	g := openBoard(t, card(t))
	s, err := loadSounder(dir, voices, g, soundSteps)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "said.i32"))
	if err != nil {
		t.Fatal(err)
	}
	said := make([]int, len(data)/4)
	for i := range said {
		said[i] = int(binary.LittleEndian.Uint32(data[4*i:]))
	}
	say := func(name string) (all []float32) {
		b := time.Now()
		turn, err := s.begin(name, g.d.Do)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: %d frames, ready in %v", name, s.voice.frames, time.Since(b).Round(time.Millisecond))
		for at := 0; at < len(said); at += talkUnit {
			last := at+talkUnit+soundAhead >= len(said)
			mels, err := s.spectrum(turn, said[at:min(len(said), at+talkUnit+soundAhead)], nil, last, g.d.Do)
			if err != nil {
				t.Fatal(err)
			}
			x, err := s.hear(turn, mels, last, g.d.Do)
			if err != nil {
				t.Fatal(err)
			}
			if all = append(all, x...); last {
				break
			}
		}
		return all
	}
	first := say(defaultVoice)
	for name := range s.voices {
		if name != defaultVoice {
			write(t, filepath.Join(voices, name+".wav"), wavFile(shorts(say(name)), voiceRate))
		}
	}
	write(t, filepath.Join(voices, defaultVoice+".wav"), wavFile(shorts(first), voiceRate))
	if off := offBy(binsOf(say(defaultVoice)), binsOf(first)); off > 1e-3 {
		t.Errorf("after the others, the first voice is off by %v", off)
	}
}
