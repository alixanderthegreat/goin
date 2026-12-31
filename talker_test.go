package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// talkerGolden is what tools/talker_fixtures.py wrote: turns of a small talker, or of the real one, that always take the likeliest token.
type talkerGolden struct {
	Names  []string
	Shapes [][]int
	Units  []struct {
		Words  []int
		Seed   int
		End    bool
		Said   []int
		Ended  bool
		Logits []float64
	}
}

func readTalker(t *testing.T, path string) (g talkerGolden) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

func checkTalker(t *testing.T, dir string, golden *talkerGolden, within float64) {
	t.Helper()
	g := openBoard(t, card(t))
	v, c, err := loadTalker(dir, g)
	if err != nil || v == nil {
		t.Fatal(v, err)
	}
	k, err := v.open(nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, u := range golden.Units {
		states := make([]float32, len(u.Words)*c.In)
		for j := range states {
			states[j] = fromF16(toF16(float32((float64((j*j%65521*31+j*7919+u.Seed)%65521)/65521 - 0.5) * 4)))
		}
		least, marks := talkUnit+1, []int{c.Start}
		if u.End {
			marks = []int{c.End, c.Start}
		}
		if i == 0 || u.End {
			least = 0
		}
		start := time.Now()
		x, err := v.read(u.Words, states, marks, g.d.Do)
		if err != nil {
			t.Fatal(err)
		}
		said, ended, err := v.say(k, x, least, talkUnit+1, 0.8, 1.05, g.d.Do)
		if err != nil {
			t.Fatal(err)
		}
		took := time.Since(start)
		worst := 0.0
		for j, want := range u.Logits[:len(u.Logits)-1] {
			worst = max(worst, math.Abs(float64(v.row[j*max(c.Sounds/40, 1)])-want))
		}
		t.Logf("unit %d: %d sounds in %v, largest difference %.3g", i, len(said), took.Round(time.Millisecond), worst)
		if !slices.Equal(said, u.Said) || ended != u.Ended {
			t.Errorf("unit %d: said %v, %v, want %v, %v", i, said, ended, u.Said, u.Ended)
		}
		if !(worst < within) {
			t.Errorf("unit %d: the logits differ by up to %v", i, worst)
		}
	}
}

func TestTalkerGPU(t *testing.T) {
	golden := readTalker(t, "testdata/talker.json")
	f := formulas{dtype: "F16"}
	for i, name := range golden.Names {
		f.add(i, name, golden.Shapes[i])
	}
	dir := t.TempDir()
	f.write(t, filepath.Join(dir, "model.safetensors"))
	write(t, filepath.Join(dir, "config.json"), []byte(`{"tts_config":{"model_type":"minicpmtts","backbone_model":"llama","condition_type":"tokens_and_hidden_merge",`+
		`"hidden_act":"silu","hidden_size":128,"intermediate_size":192,"num_attention_heads":2,"num_key_value_heads":2,"num_hidden_layers":2,"llm_dim":96,`+
		`"num_audio_tokens":90,"num_text_tokens":60,"num_vq":1,"projector_type":"mlp","normalize_projected_hidden":true,`+
		`"normalize_projected_hidden_type":"l2_norm","audio_bos_token_id":58,"text_eos_token_id":59}}`))
	checkTalker(t, dir, &golden, 0.002)
}

func TestTalkerReal(t *testing.T) {
	dir, path := os.Getenv("GOIN_TEST_OMNI"), os.Getenv("GOIN_TEST_TALKER")
	if path == "" {
		t.Skip("GOIN_TEST_TALKER names no turns")
	}
	golden := readTalker(t, path)
	checkTalker(t, dir, &golden, 0.1)
}

func TestPickSound(t *testing.T) {
	// 3 was said twice of late, 1 long ago.
	said := append([]int{1, 1, 1, 1}, slices.Repeat([]int{0, 2}, talkWindow/2)...)
	said[len(said)-1], said[len(said)-3] = 3, 3
	row := []float32{-1, 8, -2, 8.8, 4}
	if got := pickSound(row, said, 0.8, 1.05, nil); got != 1 {
		t.Errorf("picked %d of %v", got, row)
	}
	if want := float32(8.8 / 0.8 / 1.05 / 1.05); math.Abs(float64(row[3]-want)) > 1e-5 {
		t.Errorf("a repeated token has %v, want %v", row[3], want)
	}
	if !(row[0] < -1/0.8) || row[4] != 5 {
		t.Errorf("the others have %v", row)
	}
}
