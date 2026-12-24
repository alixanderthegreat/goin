package main

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var museFixtures = []string{"muse", "muse-int4"}

func mustLoadMuse(t *testing.T, dir string) *muse {
	t.Helper()
	m, err := loadMuse(dir)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// museDrift feeds the golden ids. It gives the largest difference from the golden logits, and the last ones.
func museDrift(t *testing.T, m *muse, g golden) (worst float64, last []float32) {
	t.Helper()
	for i, id := range g.IDs {
		got, err := m.step(id, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(g.Logits[i]) {
			t.Fatalf("position %d: %d logits, want %d", i, len(got), len(g.Logits[i]))
		}
		for j, want := range g.Logits[i] {
			d := math.Abs(float64(got[j]) - float64(want))
			if math.IsNaN(d) {
				d = math.Inf(1)
			}
			worst = max(worst, d)
		}
		last = got
	}
	return worst, last
}

func TestMuseGolden(t *testing.T) {
	for _, name := range museFixtures {
		t.Run(name, func(t *testing.T) {
			m, g := mustLoadMuse(t, filepath.Join("testdata", name)), readGolden(t, name)
			worst, last := museDrift(t, m, g)
			t.Logf("%d positions, largest logit difference %.3g", len(g.IDs), worst)
			if worst > tolerance {
				t.Errorf("largest difference %v", worst)
			}
			var next []int
			for len(next) < len(g.Next) {
				next = append(next, argmax(last))
				var err error
				if last, err = m.step(next[len(next)-1], true); err != nil {
					t.Fatal(err)
				}
			}
			if !slices.Equal(next, g.Next) {
				t.Errorf("made %v, want %v", next, g.Next)
			}
		})
	}
}

// TestMuseGoldenBites gets one thing wrong at a time, and expects the comparison to see each.
func TestMuseGoldenBites(t *testing.T) {
	for what, spoil := range map[string]func(*muse){
		"a window one token longer":  func(m *muse) { m.layers[0].window++ },
		"a window one token shorter": func(m *muse) { m.layers[0].window-- },
		"a layer that should turn":   func(m *muse) { m.layers[0].turns = false },
		"a layer that shouldn't":     func(m *muse) { m.layers[len(m.layers)-1].turns = true },
		"a full layer with a window": func(m *muse) { m.layers[len(m.layers)-1].window = m.c.Window },
		"the scale of the queries":   func(m *muse) { m.c.QueryScale *= 1.01 },
		"the cap on the logits":      func(m *muse) { m.c.SoftCap *= 1.1 },
		"one norm's weight":          func(m *muse) { m.layers[1].afterDown[3] += 0.1 },
	} {
		for _, name := range museFixtures {
			m := mustLoadMuse(t, filepath.Join("testdata", name))
			spoil(m)
			if worst, _ := museDrift(t, m, readGolden(t, name)); worst <= tolerance {
				t.Errorf("%s: %s moved the logits by only %v", name, what, worst)
			}
		}
	}
}

func TestMuseConfig(t *testing.T) {
	good, err := os.ReadFile("testdata/muse/config.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, change := range [][3]string{
		{`"silu"`, `"gelu"`, "hidden_activation"},
		{`"attention_bias": false`, `"attention_bias": true`, "attention_bias"},
		{`"sliding_window": 7`, `"sliding_window": 0`, "sliding_window"},
		{`"sliding_attention"`, `"chunked_attention"`, "layer type"},
		{`"eos_token_id": 2`, `"eos_token_id": 120`, "eos_token_id"},
		{`"num_hidden_layers": 6`, `"num_hidden_layers": 5`, "not one per layer"},
		{`"text_config"`, `"quantization_config": {"quant_method": "gptq"}, "text_config"`, "gptq"},
	} {
		if !strings.Contains(string(good), change[0]) {
			t.Fatalf("the fixture's config has no %s", change[0])
		}
		path := filepath.Join(t.TempDir(), "config.json")
		write(t, path, []byte(strings.Replace(string(good), change[0], change[1], 1)))
		if _, err := readMuseConfig(path); err == nil || !strings.Contains(err.Error(), change[2]) {
			t.Errorf("%s: %v", change[1], err)
		}
	}
	if _, err := load("testdata/muse"); err == nil || !strings.Contains(err.Error(), "Muse Glimmer") {
		t.Errorf("the other engine took it: %v", err)
	}
	if _, err := strayToken(t); err == nil {
		t.Error("a token outside the vocabulary was taken")
	}
	if err := run("testdata/muse", "3", []string{"5", "6"}, ""); err != nil {
		t.Error(err)
	}
	if err := run("testdata/muse", "3", []string{"5", "6"}, "6"); err == nil {
		t.Error("it ran on a card, which it can't yet")
	}
}

func strayToken(t *testing.T) ([]float32, error) {
	return mustLoadMuse(t, "testdata/muse").step(120, true)
}

// TestMuseDamage relabels a part of an int4 matrix, or takes it away.
func TestMuseDamage(t *testing.T) {
	for _, change := range [][3]string{
		{"model.layers.1.mlp.up_proj.weight_scale", "model.layers.1.mlp.up_proj.weight_scalf", "no tensor"},
		{`"dtype":"U8"`, `"dtype":"I8"`, "not"},
		{"lm_head.weight_offset", "lm_head.weight_offsex", "no tensor"},
	} {
		dir := copyModel(t, "muse-int4")
		edit(t, filepath.Join(dir, "model.safetensors"), func(b []byte) []byte {
			if !strings.Contains(string(b), change[0]) {
				t.Fatalf("the fixture has no %s", change[0])
			}
			return []byte(strings.Replace(string(b), change[0], change[1], 1))
		})
		if _, err := loadMuse(dir); err == nil || !strings.Contains(err.Error(), change[2]) {
			t.Errorf("%s: %v", change[1], err)
		}
	}
}
