package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

type speechGolden struct {
	Mels []struct {
		Mels, Samples, Frames int
		At                    [][2]int
		Want                  []float32
	}
	Texts []struct {
		Text string
		IDs  []int
	}
	Model struct {
		IDs    []int
		Names  []string
		Logits map[int][]float32
	}
	Rules whisperRules
	Loops []struct {
		Samples  int
		Prompt   []int
		Language string
		Segments []struct {
			Start, End float64
			IDs        []int
		}
	}
}

// readSpeech gives what tools/speech_fixtures.py made.
func readSpeech(t *testing.T) (g speechGolden) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "speech", "golden.json"))
	if err == nil {
		err = json.Unmarshal(data, &g)
	}
	if err != nil || len(g.Mels) != 3 || len(g.Texts) < 200 || len(g.Model.Logits) != 5 || len(g.Loops) != 5 {
		t.Fatalf("a bad golden.json: %v", err)
	}
	return g
}

// tones makes the sound that tools/speech_fixtures.py does.
func tones(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		pitch := 200 + i/soundRate*37%23*150
		noise := float64(i*7919%65521)/65521 - 0.5
		x[i] = float32(0.3*math.Sin(2*math.Pi*float64(pitch)*float64(i%soundRate)/soundRate) + 0.02*noise)
	}
	return x
}

func TestMels(t *testing.T) {
	for _, g := range readSpeech(t).Mels {
		x, frames := melsOf(tones(g.Samples), g.Mels)
		if frames != g.Frames || len(x) != g.Mels*frames {
			t.Errorf("%d samples: %d values in %d frames, want %d", g.Samples, len(x), frames, g.Frames)
			continue
		}
		worst := 0.0
		for i, at := range g.At {
			worst = max(worst, math.Abs(float64(x[at[0]*frames+at[1]]-g.Want[i])))
		}
		t.Logf("%d mels of %d samples: %d values, largest difference %.2g", g.Mels, g.Samples, len(g.At), worst)
		if !(worst < 1e-3) || len(g.At) < 50 {
			t.Errorf("%d mels of %d samples differ by up to %v", g.Mels, g.Samples, worst)
		}
	}
}

func TestMelWindow(t *testing.T) {
	x := []float32{1, 2, 3, 4, 5, 6} // 2 mels of 3 frames
	y := melWindow(x, 3, 1)
	if len(y) != 2*windowFrames || !slices.Equal(y[:3], []float32{2, 3, 0}) || !slices.Equal(y[windowFrames:][:3], []float32{5, 6, 0}) {
		t.Errorf("got %v and %v", y[:3], y[windowFrames:][:3])
	}
}

func mustSpeechTokenizer(t *testing.T) *tokenizer {
	t.Helper()
	k, err := loadByteTokenizer(filepath.Join("testdata", "speech", "tokenizer.json"), nextWhisper)
	if err != nil {
		t.Fatal(err)
	}
	return k
}

func TestSpeechText(t *testing.T) {
	k := mustSpeechTokenizer(t)
	for _, x := range readSpeech(t).Texts {
		if got := k.text(nil, x.Text); !slices.Equal(got, x.IDs) {
			t.Errorf("%q: got %v, want %v", x.Text, got, x.IDs)
		}
		var b strings.Builder
		for _, id := range x.IDs {
			b.WriteString(k.piece(id))
		}
		if b.String() != x.Text {
			t.Errorf("%q came back as %q", x.Text, b.String())
		}
	}
}

// parrot makes up odds from the pitch that a window starts with and all the tokens so far, as the fixtures' Stub does.
type parrot struct {
	r     whisperRules
	vocab int
	key   int
	ids   []int
	heard int
	reads int
	err   error
	pause chan struct{} // if set, a read waits for it or its close
	odds  func(key int, ids []int, x []float32)
}

func newParrot(r whisperRules) *parrot {
	return &parrot{r: r, vocab: r.NoTimes + 1502}
}

func (p *parrot) hear(mels []float32) error {
	p.heard++
	best := math.Inf(-1)
	for m := range len(mels) / windowFrames {
		sum := 0.0
		for _, v := range mels[m*windowFrames:][:50] {
			sum += float64(v)
		}
		if sum > best {
			best, p.key = sum, m
		}
	}
	return p.err
}

func (p *parrot) read(ids []int, at int) ([]float32, error) {
	if p.pause != nil {
		<-p.pause
	}
	if at > len(p.ids) || at+len(ids) > 448 {
		return nil, fmt.Errorf("read at %d of %d", at, len(p.ids))
	}
	p.reads++
	p.ids = append(p.ids[:at], ids...)
	x := make([]float32, p.vocab)
	if p.odds != nil {
		p.odds(p.key, p.ids, x)
		return x, nil
	}
	s, n, first := 0, len(p.ids), p.r.NoTimes+1
	for _, id := range p.ids {
		s += id
	}
	for i := range x {
		v := float64((i*7919+p.key*104729+s*1299709+n*32452843)%1000003) / 1000003 * 8
		if i >= first {
			v -= 5 + 0.05*math.Abs(float64(i-first-(p.key*37%40+n*19%1500)))
			if (p.key+s)%5 == 0 {
				v += 9
			}
		}
		x[i] = float32(v)
	}
	if (p.key+s)%23 == 0 {
		x[p.r.End] += 12
	}
	if p.ids[n-1] == p.r.Start && p.key%4 == 1 {
		x[p.r.NoTimes-1] += 25
	}
	return x, nil
}

func testTranscriber(t *testing.T, r whisperRules, m listener) *transcriber {
	t.Helper()
	if err := r.check(r.NoTimes + 1502); err != nil {
		t.Fatal(err)
	}
	return &transcriber{model: m, t: mustSpeechTokenizer(t), mels: 80, size: 448, r: r}
}

// TestTranscribe holds the loop over a recording to transformers', with nothing left to chance.
func TestTranscribe(t *testing.T) {
	was := temperatures
	temperatures = []float64{0}
	defer func() { temperatures = was }()
	g := readSpeech(t)
	for _, x := range g.Loops {
		m := newParrot(g.Rules)
		s := testTranscriber(t, g.Rules, m)
		// The prompt is made of tokens, not a text.
		s.t = &tokenizer{ranks: map[string]int{}, cut: func(string) int { return 1 }}
		var prompt strings.Builder
		for _, id := range x.Prompt {
			prompt.WriteByte(byte(id + 100))
			s.t.ranks[string([]byte{byte(id + 100)})] = id
		}
		s.t.ranks[" "] = -1
		h := hint{language: x.Language}
		if len(x.Prompt) > 0 {
			// A text gets a space in front, which is no token of the golden's prompt.
			s.t.cut = func(s string) int { return min(len(s), 1+strings.Count(s[:1], " ")) }
			s.t.ranks[" "+string([]byte{byte(x.Prompt[0] + 100)})] = x.Prompt[0]
			h.prompt = prompt.String()
		}
		got, _, err := s.run(t.Context(), tones(x.Samples), h)
		if err != nil {
			t.Errorf("%d samples: %v", x.Samples, err)
			continue
		}
		if len(got) != len(x.Segments) {
			t.Errorf("%d samples: %d segments, want %d", x.Samples, len(got), len(x.Segments))
		}
		for i, y := range got[:min(len(got), len(x.Segments))] {
			w := x.Segments[i]
			// The reference lets a segment go on after the end of the recording.
			if end := float64(x.Samples) / soundRate; w.End > end {
				w.End = end
			}
			if math.Abs(y.start-w.Start) > 0.0011 || math.Abs(y.end-w.End) > 0.0011 || !slices.Equal(y.ids, w.IDs) {
				t.Errorf("%d samples, segment %d: %.3f-%.3f %v, want %.3f-%.3f %v", x.Samples, i, y.start, y.end, y.ids, w.Start, w.End, w.IDs)
				break
			}
		}
	}
}

// TestRetry has a model that repeats itself until chance helps it.
func TestRetry(t *testing.T) {
	g := readSpeech(t)
	first := g.Rules.NoTimes + 1
	random := rand.New(rand.NewPCG(1, 2))
	for _, x := range []struct {
		name        string
		odds        func(key int, ids []int, x []float32)
		temperature float64 // -1 for any but 0
		segments    int
	}{
		{"sure", func(_ int, ids []int, x []float32) {
			x[[]int{first, 5, 6, g.Rules.End}[min(3, max(0, len(ids)-3))]] = 30
		}, 0, 1},
		{"a loop", func(_ int, ids []int, x []float32) { // the likelier start goes on for ever, the other says something
			for i := first; i < len(x); i++ {
				x[i] = -30
			}
			switch n := len(ids); {
			case n <= 3:
				x[first] = 60
			case n == 4:
				x[5], x[6] = 30, 29.9
			case n > 80:
				x[g.Rules.End] = 60
			case ids[4] == 5:
				x[5] = 30
			default:
				x[20+n*n%71] = 30
			}
		}, -1, 1},
		{"unsure", func(_ int, ids []int, x []float32) {
			for i := first; i < len(x); i++ {
				x[i] = -30
			}
			if len(ids) == 3 || len(ids) > 60 {
				x[[]int{first, g.Rules.End}[min(1, len(ids)-3)]] = 60
			}
		}, 1, 1},
		{"nobody there", func(_ int, ids []int, x []float32) {
			for i := first; i < len(x); i++ {
				x[i] = -30
			}
			if len(ids) == 1 {
				x[g.Rules.NoTimes-1] = 30
			}
			if len(ids) > 60 {
				x[g.Rules.End] = 60
			}
		}, 0, 0},
	} {
		m := newParrot(g.Rules)
		m.odds = x.odds
		got, _, err := testTranscriber(t, g.Rules, m).run(t.Context(), tones(soundRate*10), hint{language: "en", random: random})
		if err != nil || len(got) != x.segments {
			t.Errorf("%s: %d segments, %v", x.name, len(got), err)
			continue
		}
		if x.temperature < 0 && len(got) > 0 && got[0].temperature > 0 && got[0].ids[1] == 6 {
			continue
		}
		if len(got) > 0 && got[0].temperature != x.temperature {
			t.Errorf("%s: taken at %v (sure %v, repeats %v), want %v", x.name, got[0].temperature, got[0].sure, got[0].repeats, x.temperature)
		}
	}
}

func TestChance(t *testing.T) {
	x := []float32{0.1, 0.5, 0, 0.3, 0.1}
	if total := fewest(x, 2); math.Abs(total-0.8) > 1e-6 || !slices.Equal(x, []float32{0, 0.5, 0, 0.3, 0}) {
		t.Errorf("the best two are %v, %v together", x, total)
	}
	random := rand.New(rand.NewPCG(3, 4))
	for _, temperature := range []float64{0, 0.5, 1} {
		n := 0
		for range 20000 {
			switch chance(x, temperature, random) {
			case 1:
				n++
			case 3:
			default:
				t.Fatal("one that can't be was picked")
			}
		}
		want := 1.0
		if temperature > 0 {
			a, b := math.Pow(0.5, 1/temperature), math.Pow(0.3, 1/temperature)
			want = a / (a + b)
		}
		if got := float64(n) / 20000; math.Abs(got-want) > 0.015 {
			t.Errorf("at %v the best came %v of the time, want %v", temperature, got, want)
		}
	}
}

// TestQuiet has stretches with nothing said, which the model must not be asked about.
func TestQuiet(t *testing.T) {
	g := readSpeech(t)
	const second = soundRate
	quieter := func(x []float32, by float32) []float32 {
		for i := range x {
			x[i] *= by
		}
		return x
	}
	words := tones(30 * second) // with pauses, as speech has
	for i := range words {
		if i/(second/4)%3 == 0 {
			words[i] *= 0.05
		}
	}
	hum := func(n int) []float32 { return quieter(tones(n), 0.0005) }
	click := make([]float32, 10*second)
	for i := range 300 {
		click[5*second+i] = 0.8
	}
	offset := make([]float32, 5*second)
	for i := range offset {
		offset[i] = 0.4
	}
	for _, x := range []struct {
		name  string
		sound []float32
		heard int
		start float64 // of the first segment
	}{
		{"nothing", nil, 0, 0},
		{"one sample", []float32{0.5}, 0, 0},
		{"silence", make([]float32, 70*second), 0, 0},
		{"a hum", hum(20 * second), 0, 0},
		{"a click", click, 0, 0},
		{"an offset", offset, 0, 0},
		{"sound", tones(20 * second), 1, 0},
		{"a late start", append(make([]float32, 65*second), tones(5*second)...), 1, 60},
		{"a quiet voice after a loud one", append(tones(30*second), quieter(words, 0.01)...), 2, 0},
	} {
		m := newParrot(g.Rules)
		m.odds = func(_ int, ids []int, x []float32) { // a time, 80 words and the end
			switch n := len(ids) - slices.Index(ids, g.Rules.Start); {
			case n == 3:
				x[g.Rules.NoTimes+1] = 30
			case n < 84:
				x[20+n*n%71] = 30
			default:
				x[g.Rules.End] = 30
			}
		}
		got, _, err := testTranscriber(t, g.Rules, m).run(t.Context(), x.sound, hint{language: "en"})
		if err != nil || m.heard != x.heard || (len(got) > 0) != (x.heard > 0) {
			t.Errorf("%s: %d windows heard, want %d; %d segments, %v", x.name, m.heard, x.heard, len(got), err)
		} else if len(got) > 0 && math.Abs(got[0].start-x.start) > 0.5 {
			t.Errorf("%s: starts at %v, want %v", x.name, got[0].start, x.start)
		}
	}
}

// TestEarlier looks at what the model is told of the text before a window: none of it if that was a guess, or if the
// window is much quieter. And of a quiet window a few words aren't believed.
func TestEarlier(t *testing.T) {
	g := readSpeech(t)
	m := newParrot(g.Rules)
	first := g.Rules.NoTimes + 1
	var told [][]int
	m.odds = func(_ int, ids []int, x []float32) {
		for i := first; i < len(x); i++ {
			x[i] = -30
		}
		from := slices.Index(ids, g.Rules.Start)
		n := len(ids) - from - 3
		most := 40
		if m.heard == 6 {
			most = 2
		}
		switch {
		case n < 0:
		case n == 0:
			if len(told) < m.heard {
				told = append(told, slices.Clone(ids[:from]))
			}
			x[first] = 60
		case n > most:
			x[g.Rules.End] = 60
		case m.heard != 2: // that one is unsure of everything
			x[20+n*n%71] = 60
		}
	}
	sound := tones(6 * windowSound)
	for i := range sound {
		if i/(soundRate/4)%3 == 0 {
			sound[i] *= 0.05
		}
		if i >= 4*windowSound {
			sound[i] *= 0.005
		}
	}
	s := testTranscriber(t, g.Rules, m)
	got, _, err := s.run(t.Context(), sound, hint{language: "en", prompt: "a word", random: rand.New(rand.NewPCG(1, 2))})
	if err != nil || len(got) != 5 || len(told) != 6 || got[1].temperature != 1 {
		t.Fatalf("%d segments of %d windows, %v", len(got), len(told), err)
	}
	given := append([]int{g.Rules.Before}, s.t.text(nil, " a word")...)
	upTo := func(n int) []int {
		all := slices.Clone(given)
		for _, x := range got[:n] {
			all = append(all, x.ids...)
		}
		return all
	}
	for i, want := range [][]int{given, upTo(1), given, upTo(3), given, given} {
		if !slices.Equal(told[i], want) {
			t.Errorf("window %d: told %v, want %v", i+1, told[i], want)
		}
	}
}

// wav makes a file. It has a chunk of an odd length before the sound.
func wav(rate, channels, bits, kind int, body []byte) []byte {
	b := []byte("RIFF\x00\x00\x00\x00WAVEfmt ")
	b = binary.LittleEndian.AppendUint32(b, 16)
	for _, v := range []uint16{uint16(kind), uint16(channels)} {
		b = binary.LittleEndian.AppendUint16(b, v)
	}
	b = binary.LittleEndian.AppendUint32(b, uint32(rate))
	b = binary.LittleEndian.AppendUint32(b, uint32(rate*channels*bits/8))
	b = binary.LittleEndian.AppendUint16(b, uint16(channels*bits/8))
	b = binary.LittleEndian.AppendUint16(b, uint16(bits))
	b = append(b, "LIST\x03\x00\x00\x00abc\x00data"...)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(body)))
	return append(b, body...)
}

func pcm(x []float32) []byte {
	var b []byte
	for _, v := range x {
		b = binary.LittleEndian.AppendUint16(b, uint16(int16(math.Round(float64(v)*32767))))
	}
	return b
}

func TestReadWAV(t *testing.T) {
	mono := []byte{0, 0x40, 0, 0x80, 0, 0} // a half, -1 and 0
	var floats []byte
	for _, v := range []float32{0.25, -0.75} {
		floats = binary.LittleEndian.AppendUint32(floats, math.Float32bits(v))
	}
	good := wav(16000, 1, 16, 1, mono)
	endless := bytes.Clone(good)
	binary.LittleEndian.PutUint32(endless[len(endless)-len(mono)-4:], math.MaxUint32)
	for name, x := range map[string]struct {
		data []byte
		want []float32
	}{
		"mono":          {good, []float32{0.5, -1, 0}},
		"stereo":        {wav(16000, 2, 16, 1, append(mono, 0, 0x20)), []float32{-0.25, 0.125}},
		"floats":        {wav(16000, 1, 32, 3, floats), []float32{0.25, -0.75}},
		"no length":     {endless, []float32{0.5, -1, 0}},
		"half a sample": {wav(16000, 1, 16, 1, mono[:5]), []float32{0.5, -1}},
		"empty":         {wav(16000, 1, 16, 1, nil), []float32{}},
	} {
		if got, err := readWAV(x.data); err != nil || !slices.Equal(got, x.want) {
			t.Errorf("%s: got %v, %v, want %v", name, got, err, x.want)
		}
	}
	for want, data := range map[string][]byte{
		"isn't a WAV":    []byte("ID3\x04 an mp3 of some length"),
		"44100 samples":  wav(44100, 1, 16, 1, mono),
		"of 24 bits":     wav(16000, 1, 24, 1, mono),
		"0 channels":     wav(16000, 0, 16, 1, mono),
		"no sound":       good[:36],
		"header is miss": append([]byte("RIFF\x00\x00\x00\x00WAVEdata\x02\x00\x00\x00"), 1, 2),
		"isn't a number": wav(16000, 1, 32, 3, []byte{0, 0, 0xc0, 0x7f}),
	} {
		if _, err := readWAV(data); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v, want one with %q", err, want)
		}
	}
	for n := range good { // a file cut off anywhere is no reason to panic
		readWAV(good[:n])
	}
}

func speechServer(t *testing.T, m *parrot) (*httptest.Server, *server, *lines) {
	t.Helper()
	out := &lines{}
	s := newServer("", "secret", nil, nil, out)
	s.speech = newSpeech("ear", testTranscriber(t, m.r, m))
	h := httptest.NewServer(s.handler())
	t.Cleanup(h.Close)
	return h, s, out
}

func postSpeech(ctx context.Context, h *httptest.Server, file []byte, fields ...string) (int, string, error) {
	var b bytes.Buffer
	w := multipart.NewWriter(&b)
	for i := 0; i < len(fields); i += 2 {
		w.WriteField(fields[i], fields[i+1])
	}
	if file != nil {
		f, _ := w.CreateFormFile("file", "x.wav")
		f.Write(file)
	}
	w.Close()
	r, _ := http.NewRequestWithContext(ctx, "POST", h.URL+"/v1/audio/transcriptions", &b)
	r.Header.Set("Content-Type", w.FormDataContentType())
	r.Header.Set("Authorization", "Bearer secret")
	resp, err := http.DefaultClient.Do(r)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	return resp.StatusCode, string(body), err
}

// speaks has a parrot say " the" and " of" with their times, and a language.
func speaks(t *testing.T) *parrot {
	r := readSpeech(t).Rules
	k := mustSpeechTokenizer(t)
	// The words' ids are above the small model's, so its control tokens move out of their way.
	const by = 3000
	for _, id := range []*int{&r.Start, &r.End, &r.NoTimes, &r.Before} {
		*id += by
	}
	for _, ids := range []map[string]int{r.Languages, r.Tasks} {
		for name := range ids {
			ids[name] += by
		}
	}
	r.Suppress, r.SuppressFirst = nil, nil
	first := r.NoTimes + 1
	says := []int{first, k.ranks[" the"], first + 50, first + 60, k.ranks[" of"], first + 100, r.End}
	m := newParrot(r)
	m.odds = func(_ int, ids []int, x []float32) {
		if n := len(ids) - slices.Index(ids, r.Start); n == 1 {
			x[r.Languages["<|fr|>"]] = 9
		} else {
			x[says[min(max(0, n-3), len(says)-1)]] = 40
		}
	}
	return m
}

func TestServeSpeech(t *testing.T) {
	m := speaks(t)
	h, _, out := speechServer(t, m)
	file := wav(16000, 1, 16, 1, pcm(tones(3*soundRate)))
	for _, x := range []struct {
		want   string
		fields []string
	}{
		{`{"text":"the of"}` + "\n", nil},
		{`{"text":"the of"}` + "\n", []string{"model", "ear", "language", "en", "prompt", "Some words", "temperature", "0", "stream", "false", "response_format", "json"}},
		{"the of\n", []string{"response_format", "text", "timestamp_granularities[]", "segment"}},
	} {
		if status, body, err := postSpeech(t.Context(), h, file, x.fields...); status != 200 || body != x.want || err != nil {
			t.Errorf("%v: %d %q %v", x.fields, status, body, err)
		}
		if i := slices.Index(x.fields, "prompt"); i >= 0 {
			want := append([]int{m.r.Before}, mustSpeechTokenizer(t).text(nil, " "+x.fields[i+1])...)
			if !slices.Equal(m.ids[:min(len(m.ids), len(want))], want) {
				t.Errorf("the model read %v, want %v first", m.ids, want)
			}
		} else if m.ids[0] != m.r.Start {
			t.Errorf("the model read %v without a prompt", m.ids)
		}
	}
	status, body, err := postSpeech(t.Context(), h, file, "response_format", "verbose_json")
	var got struct {
		Task, Language, Text string
		Duration             float64
		Segments             []struct {
			ID, Seek    int
			Start, End  float64
			Text        string
			Tokens      []int
			Temperature *float64
			Sure        float64  `json:"avg_logprob"`
			Repeats     float64  `json:"compression_ratio"`
			Silent      *float64 `json:"no_speech_prob"`
		}
	}
	if err == nil {
		err = json.Unmarshal([]byte(body), &got)
	}
	if err != nil || status != 200 || got.Task != "transcribe" || got.Language != "fr" || got.Text != "the of" || got.Duration != 3 || len(got.Segments) != 2 {
		t.Fatalf("%d %s %v", status, body, err)
	}
	if a, b := got.Segments[0], got.Segments[1]; a.Start != 0 || a.End != 1 || a.Text != "the" || b.ID != 1 || math.Abs(b.Start-1.2) > 1e-9 || b.End != 2 || b.Text != "of" ||
		len(b.Tokens) != 3 || a.Temperature == nil || a.Silent == nil || a.Sure > 0 || a.Repeats <= 0 {
		t.Errorf("segments: %+v", got.Segments)
	}

	r, _ := http.NewRequest("GET", h.URL+"/v1/models", nil)
	r.Header.Set("Authorization", "Bearer secret")
	resp, err := http.DefaultClient.Do(r)
	if err != nil {
		t.Fatal(err)
	}
	list, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if !strings.Contains(string(list), `"id":"ear"`) || strings.Count(string(list), `"id"`) != 1 {
		t.Errorf("models: %s", list)
	}
	if status, _ := post(t, h, `{`+hello+`}`); status != 404 {
		t.Errorf("a chat without a chat model: %d", status)
	}
	if resp, err := http.Post(h.URL+"/v1/audio/transcriptions", "text/plain", nil); err != nil || resp.StatusCode != 401 {
		t.Errorf("without a key: %v %v", resp, err)
	}
	for line := range strings.Lines(out.String()) {
		if line = strings.TrimSpace(line); !requestLine.MatchString(line) || strings.Contains(line, " the") {
			t.Errorf("a line that nobody reads, or that tells: %s", line)
		}
	}
	if !strings.Contains(out.String(), "audio=3.0s segments=2 ") {
		t.Errorf("the log: %s", out)
	}
}

func TestServeSpeechRefuses(t *testing.T) {
	m := speaks(t)
	h, _, _ := speechServer(t, m)
	file := wav(16000, 1, 16, 1, pcm(tones(soundRate)))
	for _, x := range []struct {
		status int
		want   string
		file   []byte
		fields []string
	}{
		{404, "no model", file, []string{"model", "small"}},
		{400, "response_format", file, []string{"response_format", "srt"}},
		{400, "language", file, []string{"language", "english"}},
		{400, "temperature", file, []string{"temperature", "1.5"}},
		{400, "temperature", file, []string{"temperature", "NaN"}},
		{400, "stream", file, []string{"stream", "true"}},
		{400, "granularities", file, []string{"timestamp_granularities[]", "segment", "timestamp_granularities[]", "word"}},
		{400, "chunking_strategy", file, []string{"chunking_strategy", "auto"}},
		{400, "0 files", nil, []string{"model", "ear"}},
		{400, "isn't a WAV", []byte("hello"), nil},
		{413, "too large", make([]byte, maxBody+1), nil},
	} {
		if status, body, err := postSpeech(t.Context(), h, x.file, x.fields...); status != x.status || !strings.Contains(body, x.want) || err != nil {
			t.Errorf("%v: %d %.200s %v, want %d with %q", x.fields, status, body, err, x.status, x.want)
		}
	}
	if m.heard > 0 {
		t.Error("the model was asked")
	}
}

func TestServeSpeechTurns(t *testing.T) {
	m := speaks(t)
	m.pause = make(chan struct{})
	h, s, out := speechServer(t, m)
	file := wav(16000, 1, 16, 1, pcm(tones(soundRate)))
	wait := func(what string, f func() bool) {
		t.Helper()
		for end := time.Now().Add(5 * time.Second); !f(); time.Sleep(time.Millisecond) {
			if time.Now().After(end) {
				t.Fatal("waited too long for " + what)
			}
		}
	}
	ctx, leave := context.WithCancel(t.Context())
	left := make(chan error, 2)
	go func() { _, _, err := postSpeech(ctx, h, file); left <- err }()
	wait("the first", func() bool { return len(s.speech.turn) == 1 })
	sent := make(chan httptrace.WroteRequestInfo, 1)
	traced := httptrace.WithClientTrace(ctx, &httptrace.ClientTrace{WroteRequest: func(i httptrace.WroteRequestInfo) { sent <- i }})
	go func() { _, _, err := postSpeech(traced, h, file); left <- err }()
	done := make(chan string, 1)
	go func() { _, body, _ := postSpeech(t.Context(), h, file); done <- body }()
	<-sent
	leave()
	<-left
	<-left
	close(m.pause)
	if body := <-done; !strings.Contains(body, `"the"`) { // the rest is after the end
		t.Errorf("the one who stayed got %s", body)
	}
	wait("the log", func() bool { return strings.Count(out.String(), "status=499") == 2 })
	if len(s.failed) > 0 {
		t.Error("a caller who left counts as a failure")
	}

	m.err = errors.New("the card is on fire")
	if status, body, _ := postSpeech(t.Context(), h, file); status != 500 || strings.Contains(body, "fire") {
		t.Errorf("a failure: %d %s", status, body)
	}
	if err := <-s.failed; err != m.err {
		t.Errorf("the server was told %v", err)
	}
}

// makeWhisper writes the model that tools/speech_fixtures.py computes with.
func makeWhisper(t *testing.T, g *speechGolden, dtype string) string {
	t.Helper()
	const d, enc, dec = 128, 192, 160
	vocab := g.Rules.NoTimes + 1502
	config, _ := json.Marshal(map[string]any{"model_type": "whisper", "activation_function": "gelu", "d_model": d, "num_mel_bins": 80, "vocab_size": vocab,
		"max_source_positions": 1500, "max_target_positions": 448, "encoder_layers": 2, "decoder_layers": 2, "encoder_attention_heads": 2,
		"decoder_attention_heads": 2, "encoder_ffn_dim": enc, "decoder_ffn_dim": dec})
	f := formulas{dtype: dtype}
	for i, name := range g.Model.Names {
		inner := enc
		if strings.Contains(name, "decoder") {
			inner = dec
		}
		norm, bias := strings.Contains(name, "layer_norm"), strings.HasSuffix(name, ".bias")
		var shape []int
		switch {
		case strings.HasSuffix(name, "fc1.weight"):
			shape = []int{inner, d}
		case strings.HasSuffix(name, "fc2.weight"):
			shape = []int{d, inner}
		case strings.HasSuffix(name, "fc1.bias"):
			shape = []int{inner}
		case norm || bias:
			shape = []int{d}
		case strings.HasSuffix(name, "conv1.weight"):
			shape = []int{d, 80, 3}
		case strings.HasSuffix(name, "conv2.weight"):
			shape = []int{d, d, 3}
		case strings.HasSuffix(name, "embed_tokens.weight"):
			shape = []int{vocab, d}
		case strings.HasSuffix(name, "encoder.embed_positions.weight"):
			shape = []int{1500, d}
		case strings.HasSuffix(name, "embed_positions.weight"):
			shape = []int{448, d}
		default:
			shape = []int{d, d}
		}
		f.add(i, name, shape)
	}
	dir := t.TempDir()
	write(t, filepath.Join(dir, "config.json"), config)
	f.write(t, filepath.Join(dir, "model.safetensors"))
	return dir
}

// formulas are tensors whose values the fixtures' tools compute too.
type formulas struct {
	dtype  string
	header map[string]any
	data   []byte
}

func (f *formulas) add(i int, name string, shape []int) {
	n, scale, add := 1, 0.4, 0.0
	for _, x := range shape {
		n *= x
	}
	norm := strings.Contains(name, "layer_norm")
	if norm || len(shape) == 1 {
		scale = 0.5
	} else if strings.Contains(name, "embed") {
		scale = 0.6
	}
	if norm && strings.HasSuffix(name, ".weight") {
		add = 1
	}
	from := len(f.data)
	for j := range n {
		h := toF16(float32((float64((j*j%65521*31+j*7919+1000*i)%65521)/65521-0.5)*scale + add))
		if f.dtype == "F16" {
			f.data = binary.LittleEndian.AppendUint16(f.data, h)
		} else {
			f.data = binary.LittleEndian.AppendUint32(f.data, math.Float32bits(fromF16(h)))
		}
	}
	if f.header == nil {
		f.header = map[string]any{}
	}
	f.header[name] = map[string]any{"dtype": f.dtype, "shape": shape, "data_offsets": []int{from, len(f.data)}}
}

func (f *formulas) write(t *testing.T, path string) {
	t.Helper()
	names, _ := json.Marshal(f.header)
	for len(names)%8 != 0 {
		names = append(names, ' ')
	}
	write(t, path, append(append(binary.LittleEndian.AppendUint64(nil, uint64(len(names))), names...), f.data...))
}

func TestWhisperGPU(t *testing.T) {
	index := card(t)
	g := readSpeech(t)
	for _, dtype := range []string{"F16", "F32"} {
		w, err := loadWhisper(makeWhisper(t, &g, dtype), index)
		if err != nil {
			t.Fatal(err)
		}
		defer w.close()
		mels, _ := melsOf(tones(g.Mels[0].Samples), 80)
		ids := g.Model.IDs
		check := func(how string, at int, got []float32, err error) {
			t.Helper()
			if err != nil {
				t.Fatal(err)
			}
			worst := 0.0
			for i, want := range g.Model.Logits[at] {
				worst = max(worst, math.Abs(float64(got[13*i]-want)))
			}
			t.Logf("%s, %s: after token %d, largest difference %.3g", dtype, how, at, worst)
			if !(worst < 0.02) {
				t.Errorf("%s, %s: after token %d the logits differ by up to %v", dtype, how, at, worst)
			}
		}
		// What was heard and read before must not matter.
		if err := w.hear(make([]float32, len(mels))); err != nil {
			t.Fatal(err)
		}
		if _, err := w.read(ids, 0); err != nil {
			t.Fatal(err)
		}
		if err := w.hear(mels); err != nil {
			t.Fatal(err)
		}
		all, err := w.read(ids[:21], 0) // many rows, on the tensor cores
		check("many", 20, all, err)
		all, err = w.read(ids[21:24], 21) // a few
		check("few", 23, all, err)
		for at := 24; at < len(ids); at++ { // and one by one
			if all, err = w.read(ids[at:at+1], at); at == 26 || at == 29 {
				check("one", at, all, err)
			}
		}
		all, err = w.read(ids[21:22], 21) // going back
		check("again", 21, all, err)
		for _, x := range []struct {
			ids []int
			at  int
		}{{nil, 0}, {[]int{1}, 448}, {[]int{-1}, 0}, {[]int{w.c.Vocab}, 0}, {make([]int, 449), 0}} {
			if _, err := w.read(x.ids, x.at); err == nil {
				t.Errorf("%d tokens at %d were read", len(x.ids), x.at)
			}
		}
		if w.hear(mels[1:]) == nil {
			t.Error("a short window was heard")
		}
	}
}

func TestWhisperRefuses(t *testing.T) {
	g := readSpeech(t)
	good := makeWhisper(t, &g, "F16")
	data, err := os.ReadFile(filepath.Join(good, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	for from, to := range map[string]string{`"model_type":"whisper"`: `"model_type":"voxtral"`, `"d_model":128`: `"d_model":120`, `"num_mel_bins":80`: `"num_mel_bins":81`,
		`"gelu"`: `"relu"`, `"decoder_attention_heads":2`: `"decoder_attention_heads":4`, `"max_target_positions":448`: `"max_target_positions":4480`, `"encoder_layers":2`: `"encoder_layers":0`} {
		dir := t.TempDir()
		if !strings.Contains(string(data), from) {
			t.Fatalf("no %s", from)
		}
		write(t, filepath.Join(dir, "config.json"), []byte(strings.Replace(string(data), from, to, 1)))
		if _, err := loadWhisper(dir, 0); err == nil || !strings.Contains(err.Error(), "unsupported") {
			t.Errorf("%s: %v", to, err)
		}
	}
	for name, change := range map[string]func(r *whisperRules){
		"no languages": func(r *whisperRules) { r.Languages = nil }, "no task": func(r *whisperRules) { r.Tasks = nil }, "no times": func(r *whisperRules) { r.NoTimes = 0 },
		"no end": func(r *whisperRules) { r.End = 0 }, "a wild token": func(r *whisperRules) { r.Suppress = []int{1 << 30} }, "none before": func(r *whisperRules) { r.Before = 0 },
	} {
		r := g.Rules
		if change(&r); r.check(r.NoTimes+1502) == nil {
			t.Errorf("%s: taken", name)
		}
	}
}
