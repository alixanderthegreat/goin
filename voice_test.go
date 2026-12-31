package main

import (
	"math"
	"slices"
	"testing"
)

func TestPlaces(t *testing.T) {
	p := places{room: 10}
	take := func(n int, want ...int) {
		t.Helper()
		got, err := p.take(n)
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("took %v, %v, want %v", got, err, want)
		}
	}
	take(4, 0, 1, 2, 3)
	take(3, 4, 5, 6)
	if p.trim(4, 3); len(p.rows) != 7 {
		t.Errorf("forgot some of %d rows it has room for", 7)
	}
	take(3, 7, 8, 9)
	before := p
	if p.trim(4, 3); !slices.Equal(p.rows, []int{0, 1, 2, 3, 7, 8, 9}) {
		t.Errorf("kept %v", p.rows)
	}
	take(2, 4, 5)
	if !slices.Equal(p.rows, []int{0, 1, 2, 3, 7, 8, 9, 4, 5}) || len(before.rows) != 10 {
		t.Errorf("the rows are %v, and were %v", p.rows, before.rows)
	}
	if _, err := p.take(2); err == nil {
		t.Error("it took rows that aren't there")
	}
}

// TestWaves turns a sound into its spectra and back.
func TestWaves(t *testing.T) {
	x := make([]float32, 960)
	for i := range x {
		x[i] = float32(0.5*math.Sin(float64(i)/7) + 0.2*math.Cos(float64(i*i)/900))
	}
	raw := spectra(x)
	for t := 0; t < len(raw); t += 2 * waveBins {
		for k := range waveBins {
			re, im := float64(raw[t+k]), float64(raw[t+waveBins+k])
			// The last layer gives a phase as what its sine is, so only those up to one can be written.
			angle := math.Atan2(im, re)
			if math.Abs(angle) > 1 {
				angle = math.Copysign(1, angle)
			}
			raw[t+k], raw[t+waveBins+k] = float32(math.Log(math.Hypot(re, im)+1e-9)), float32(math.Asin(angle))
		}
	}
	if got := soundOf(raw); len(got) != len(x) {
		t.Errorf("%d samples of %d", len(got), len(x))
	}
	// A constant has no phase at all.
	for i := range x {
		x[i] = 0.25
	}
	raw = spectra(x)
	for t := 0; t < len(raw); t += 2 * waveBins {
		for k := range waveBins {
			re := float64(raw[t+k])
			raw[t+k], raw[t+waveBins+k] = float32(math.Log(math.Abs(re)+1e-12)), 0
			if re < 0 { // the window's own bins have the other sign, which a phase of up to one can't say
				raw[t+k] = -30
			}
		}
	}
	for i, v := range soundOf(raw)[100:200] {
		if v < 0.1 || v > 0.5 {
			t.Fatalf("sample %d is %v", 100+i, v)
		}
	}
}

func TestWAVFile(t *testing.T) {
	x := make([]float32, 1600)
	for i := range x {
		x[i] = float32(math.Sin(float64(i) / 10))
	}
	x[0], x[1] = 2, -2
	got, err := readWAV(wavFile(shorts(x), 16000))
	if err != nil || len(got) != len(x) {
		t.Fatal(len(got), err)
	}
	for i := range got {
		if math.Abs(float64(got[i]-max(-1, min(1, x[i])))) > 1e-4 {
			t.Fatalf("sample %d is %v, not %v", i, got[i], x[i])
		}
	}
}

func TestReadVoice(t *testing.T) {
	yes := true
	for _, x := range []struct {
		name   string
		q      request
		mute   bool
		spoken bool
		format string
		fails  bool
	}{
		{name: "text", q: request{Modalities: []string{"text"}}, mute: true},
		{name: "in one piece", q: request{Modalities: []string{"text", "audio"}}, spoken: true, format: "wav"},
		{name: "a stream", q: request{Modalities: []string{"audio"}, Stream: true, Audio: &spokenAudio{Voice: "default"}}, spoken: true, format: "pcm16"},
		{name: "a stream of files", q: request{Modalities: []string{"audio"}, Stream: true, Audio: &spokenAudio{Format: "wav"}}, fails: true},
		{name: "mp3", q: request{Modalities: []string{"audio"}, Audio: &spokenAudio{Format: "mp3"}}, fails: true},
		{name: "another voice", q: request{Modalities: []string{"audio"}, Audio: &spokenAudio{Voice: "alloy"}}, fails: true},
		{name: "a picture", q: request{Modalities: []string{"image"}}, fails: true},
		{name: "no voice", q: request{Modalities: []string{"audio"}}, mute: true, fails: true},
		{name: "reasoning", q: request{Modalities: []string{"audio"}, chat: chat{Thinking: &yes}}, fails: true},
		{name: "a grammar", q: request{Modalities: []string{"audio"}, Grammar: "root ::= \"a\""}, fails: true},
	} {
		v := &voice{}
		if x.mute {
			v = nil
		}
		q := &order{request: x.q}
		err := q.readVoice(v)
		if (err != nil) != x.fails {
			t.Errorf("%s: %v", x.name, err)
		} else if err == nil && (q.spoken != x.spoken || q.spoken && q.Audio.Format != x.format) {
			t.Errorf("%s: spoken %v, %+v", x.name, q.spoken, q.Audio)
		}
	}
}

// TestOmniSpoken: words that are heard end at their mark, and calls aren't said.
func TestOmniSpoken(t *testing.T) {
	k := mustOmniTokenizer(t, omniTextDir)
	const mark = 1 << 20
	k.names[mark] = spokenEnd
	c := &chat{spoken: true}
	r := omniFormat(k).reader(c, "call").(*omniReply)
	heard := 0
	for _, id := range append(k.markup(nil, "Oslo."+callOpen+"\nhm"+callClose+"Yes"), mark) {
		if r.speaks(id) {
			heard++
		}
		r.add(id)
	}
	if want := len(k.markup(nil, "Oslo.")) + len(k.markup(nil, "Yes")); heard != want || !r.ended() {
		t.Errorf("%d words heard, want %d; ended: %v", heard, want, r.ended())
	}
}
