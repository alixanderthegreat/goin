package main

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/alixanderthegreat/goin/cuda"
)

// wavOf makes a WAV file of samples, in base64.
func wavOf(samples []float32) string {
	var body []byte
	for _, x := range samples {
		body = binary.LittleEndian.AppendUint16(body, uint16(int16(math.Round(float64(x)*32767))))
	}
	return base64.StdEncoding.EncodeToString(wav(soundRate, 1, 16, 1, body))
}

func openBoard(t *testing.T, index int) *board {
	t.Helper()
	g := &board{}
	if err := g.open(index, (*cuda.Device).Speech, func() error { return nil }); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { g.d.Close() })
	return g
}

// TestEarsGPU compares vectors with those of transformers' Whisper blocks, made by tools/ears_fixtures.py.
func TestEarsGPU(t *testing.T) {
	g := openBoard(t, card(t))
	data, err := os.ReadFile(filepath.Join("testdata", "ears.json"))
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Names  []string
		Shapes [][]int
		Sounds []struct {
			Samples, Tokens int
			At              []int
			Want            [][]float32
		}
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	f := formulas{dtype: "F16"}
	for i, name := range golden.Names {
		f.add(i, name, golden.Shapes[i])
	}
	dir := t.TempDir()
	f.write(t, filepath.Join(dir, "model.safetensors"))
	write(t, filepath.Join(dir, "config.json"), []byte(`{"audio_config":{"model_type":"whisper","activation_function":"gelu","d_model":128,"num_mel_bins":80,`+
		`"max_source_positions":1500,"encoder_layers":2,"encoder_attention_heads":2,"encoder_ffn_dim":192},"audio_pool_step":5,"audio_chunk_length":1.0}`))
	e, err := loadEars(dir, g, 48)
	if err != nil || e == nil {
		t.Fatal(e, err)
	}
	if len(golden.Sounds) < 3 {
		t.Fatal("too few sounds")
	}
	for _, x := range golden.Sounds {
		p, err := newSound(tones(x.Samples))
		if err != nil {
			t.Fatal(err)
		}
		if err := e.hear(p, g.d.Do); err != nil {
			t.Fatal(err)
		}
		if p.cols != x.Tokens || len(p.vectors) != 48*x.Tokens {
			t.Fatalf("%d samples: %d tokens and %d values, want %d tokens", x.Samples, p.cols, len(p.vectors), x.Tokens)
		}
		worst := 0.0
		for i, at := range x.At {
			for j, want := range x.Want[i] {
				worst = max(worst, math.Abs(float64(p.vectors[at*48+3*j]-want)))
			}
		}
		t.Logf("%d samples: %d tokens, largest difference %.3g", x.Samples, x.Tokens, worst)
		if !(worst < 0.01) {
			t.Errorf("%d samples: the vectors differ by up to %v", x.Samples, worst)
		}
	}
}

// TestEarsReal compares the real ears with the reference. GOIN_TEST_OMNI is the checkpoint, and GOIN_TEST_EARS a sound: a .wav, next to
// the .f32 that tools/ears_fixtures.py makes of it.
func TestEarsReal(t *testing.T) {
	path := os.Getenv("GOIN_TEST_EARS")
	if path == "" {
		t.Skip("GOIN_TEST_EARS names no sound")
	}
	g := openBoard(t, card(t))
	e, err := loadEars(os.Getenv("GOIN_TEST_OMNI"), g, 2048)
	if err != nil || e == nil {
		t.Fatal(e, err)
	}
	file, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	p, err := omniSenses{hears: true}.hear(base64.StdEncoding.EncodeToString(file))
	if err != nil {
		t.Fatal(err)
	}
	if err := e.hear(p, g.d.Do); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(strings.TrimSuffix(path, ".wav") + ".f32")
	if err != nil || len(data) != 4*len(p.vectors) {
		t.Fatalf("%d bytes for %d values: %v", len(data), len(p.vectors), err)
	}
	worst := 1.0
	for i := range p.cols {
		var ab, aa, bb float64
		for j := range 2048 {
			a, b := float64(p.vectors[i*2048+j]), float64(math.Float32frombits(binary.LittleEndian.Uint32(data[4*(i*2048+j):])))
			ab, aa, bb = ab+a*b, aa+a*a, bb+b*b
		}
		worst = min(worst, ab/math.Sqrt(aa*bb))
	}
	t.Logf("%d tokens of %d samples: the furthest vector has a cosine of %.7f", p.cols, len(p.sound), worst)
	if !(worst > 0.999) {
		t.Error("the vectors differ")
	}
}

// TestSoundPrompt puts a sound in a chat.
func TestSoundPrompt(t *testing.T) {
	k := mustOmniTokenizer(t, omniTextDir)
	sound := wavOf(tones(2*soundRate + 700))
	ask := func(content string, e eyes) (*chat, []int, error) {
		c := &chat{eyes: e, Messages: []message{{Role: "user", Content: json.RawMessage(content)}}}
		ids, _, err := k.omniPrompt(c)
		return c, ids, err
	}
	said := `[{"type":"text","text":" What is this?"},{"type":"input_audio","input_audio":{"data":"` + sound + `","format":"wav"}},{"type":"text","text":"Tell me. "}]`
	c, ids, err := ask(said, omniSenses{hears: true})
	if err != nil || len(c.pictures) != 1 {
		t.Fatal(len(c.pictures), err)
	}
	var p *picture
	for _, p = range c.pictures {
	}
	if p.cols != 20 {
		t.Errorf("%d tokens", p.cols)
	}
	want := k.markup(nil, imStart+"user\nWhat is this?\n"+soundOpen)
	for i := range p.cols {
		want = append(want, p.id+i)
	}
	want = k.markup(want, soundClose+"\nTell me."+imEnd+"\n"+imStart+"assistant\n"+thinkOpen+"\n\n"+thinkClose+"\n\n")
	if !slices.Equal(ids, want) {
		t.Errorf("got %v\nwant %v", ids, want)
	}
	// Its places are like text's, one after the other.
	p.vectors = make([]float32, p.cols*8)
	last := noSpot
	for i, id := range ids {
		if last, err = c.pictures.next(last, id, &config{Vocab: 1 << 20, Hidden: 8}); err != nil || last != (spot{int32(i), int32(i), int32(i)}) {
			t.Fatalf("token %d is at %v: %v", i, last, err)
		}
	}
	for name, x := range map[string]struct {
		content string
		e       eyes
	}{
		"no ears":   {said, qwenEyes(1 << 20)},
		"nobody":    {said, nil},
		"no sound":  {`[{"type":"input_audio","input_audio":{"data":"aGVsbG8="}}]`, omniSenses{hears: true}},
		"too short": {`[{"type":"input_audio","input_audio":{"data":"` + wavOf(tones(300)) + `"}}]`, omniSenses{hears: true}},
		"no senses": {said, omniSenses{}},
		"a picture": {`[{"type":"image_url","image_url":{"url":"x"}}]`, omniSenses{sees: true}},
	} {
		if _, _, err := ask(x.content, x.e); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}
