package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

type draftGolden struct {
	Rounds []struct {
		Start  int         `json:"start"`
		Path   []int       `json:"path"`
		Logits [][]float32 `json:"logits"`
	} `json:"rounds"`
}

func mustDrafter(t *testing.T, m *muse) *drafter {
	t.Helper()
	d := must(loadDrafter(filepath.Join("testdata", "muse-draft"), m.c))(t)
	m.taps = d.c.Draft.Taps
	return d
}

func readDraftGolden(t *testing.T) (g draftGolden) {
	t.Helper()
	if err := json.Unmarshal(must(os.ReadFile("testdata/muse-draft/golden.json"))(t), &g); err != nil {
		t.Fatal(err)
	}
	return g
}

// draftDrift has the drafter guess where the golden rounds do. It gives the largest difference from their logits, and how many paths differ.
func draftDrift(t *testing.T, m *muse, d *drafter) (worst float64, other int) {
	t.Helper()
	ids, at := readGolden(t, "muse-int4").IDs, 0
	for _, round := range readDraftGolden(t).Rounds {
		for ; at < round.Start; at++ {
			must(m.step(ids[at], false))(t)
			d.read(m.tapped)
		}
		path, logits := d.draft(ids[at], &m.embed, &m.head)
		other += btoi(!slices.Equal(path, round.Path))
		for i, row := range round.Logits {
			for j, want := range row {
				worst = max(worst, math.Abs(float64(logits[i][j])-float64(want)))
			}
		}
	}
	return worst, other
}

// TestDraftGolden holds the drafter to its authors' own code.
func TestDraftGolden(t *testing.T) {
	m := mustLoadMuse(t, "testdata/muse-int4")
	worst, other := draftDrift(t, m, mustDrafter(t, m))
	t.Logf("largest logit difference %.3g", worst)
	if !(worst <= tolerance) || other != 0 {
		t.Errorf("largest difference %v, %d other paths", worst, other)
	}
}

func TestDraftGoldenBites(t *testing.T) {
	for what, spoil := range map[string]func(*muse, *drafter){
		"a window one token longer":  func(m *muse, d *drafter) { d.c.Window++ },
		"a window one token shorter": func(m *muse, d *drafter) { d.c.Window-- },
		"one norm's weight":          func(m *muse, d *drafter) { d.layers[2].normK[3] += 0.1 },
		"the weights on the way in":  func(m *muse, d *drafter) { d.layers[1].innerMix.base[5] += 0.1 },
		"those on the way out":       func(m *muse, d *drafter) { d.layers[1].innerMix.base[3*d.c.Hidden+5] += 0.1 },
		"another mask":               func(m *muse, d *drafter) { d.c.Draft.Mask++ },
	} {
		m := mustLoadMuse(t, "testdata/muse-int4")
		d := mustDrafter(t, m)
		spoil(m, d)
		if worst, _ := draftDrift(t, m, d); worst <= tolerance {
			t.Errorf("%s moved the logits by only %v", what, worst)
		}
	}
	for what, spoil := range map[string]func(*drafter){
		"one codebook for both": func(d *drafter) { d.before = d.then },
		"fewer candidates":      func(d *drafter) { d.c.Draft.Top = 1 },
	} {
		m := mustLoadMuse(t, "testdata/muse-int4")
		d := mustDrafter(t, m)
		spoil(d)
		if _, other := draftDrift(t, m, d); other == 0 {
			t.Errorf("%s changed no path", what)
		}
	}
}

func TestDraftConfig(t *testing.T) {
	m := mustLoadMuse(t, "testdata/muse-int4")
	good := string(must(os.ReadFile("testdata/muse-draft/config.json"))(t))
	for _, change := range [][3]string{
		{`"DFlash2DraftModel"`, `"DFlashDraftModel"`, "architectures"},
		{`"vocab_size": 64`, `"vocab_size": 65`, "another model"},
		{`"is_causal": false`, `"is_causal": true`, "is_causal"},
		{`"conv_kernel_size": 2`, `"conv_kernel_size": 3`, "conv_kernel_size"},
		{`"conv_group_size": 16`, `"conv_group_size": 16, "final_logit_softcapping": 20`, "scaled"},
		{`"mask_token_id": 3`, `"mask_token_id": 64`, "mask_token_id"},
		{`"sliding_attention"`, `"full_attention"`, "layer_types"},
		{`"selector_top_k": 4`, `"selector_top_k": 0`, "selector_top_k"},
	} {
		if !strings.Contains(good, change[0]) {
			t.Fatalf("the fixture's config has no %s", change[0])
		}
		dir := t.TempDir()
		write(t, filepath.Join(dir, "config.json"), []byte(strings.Replace(good, change[0], change[1], 1)))
		if _, err := loadDrafter(dir, m.c); err == nil || !strings.Contains(err.Error(), change[2]) {
			t.Errorf("%s: %v", change[1], err)
		}
	}
}

func TestBestOf(t *testing.T) {
	got := bestOf([]float32{1, 5, 3, 5, 2, 9, 0}, 4)
	if want := []scored{{5, 9}, {1, 5}, {3, 5}, {2, 3}}; !slices.Equal(got, want) {
		t.Errorf("%v, want %v", got, want)
	}
}

// TestFork has two places of two tokens. After token 1, the likelier at the first, either may come; after 2 it is sure to be 3.
func TestFork(t *testing.T) {
	c := &draftConfig{}
	c.Draft.Rank = 1
	d := &drafter{c: c, before: mat{rows: 5, cols: 1, f: []float32{0, 0, 20, 0, 0}}, then: mat{rows: 5, cols: 1, f: []float32{0, 0, 0, 1, 0}}}
	best, gates := [][]scored{{{1, 0.3}, {2, 0}}, {{3, 0}, {4, 0}}}, [][]float32{{1}, {1}}
	for most, want := range map[int]fork{
		1: {[]int{0, 1}, []int{-1, 0}},
		4: {[]int{0, 1, 2, 3, 3}, []int{-1, 0, 0, 2, 1}},
		9: {[]int{0, 1, 2, 3, 3, 4, 4}, []int{-1, 0, 0, 2, 1, 1, 2}},
	} {
		if got := d.fork(0, best, gates, most); !slices.Equal(got.ids, want.ids) || !slices.Equal(got.on, want.on) {
			t.Errorf("up to %d: %v, want %v", most, got, want)
		}
	}
}
