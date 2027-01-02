package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// TestMakeMuse makes a pack of the small Muse, in more than one go, and expects the model to say about the same with it.
func TestMakeMuse(t *testing.T) {
	t.Run("card", func(t *testing.T) { testMakeMuse(t, card(t)) })
	t.Run("processor", func(t *testing.T) { testMakeMuse(t, -1) })
}

func testMakeMuse(t *testing.T, index int) {
	small := func() *muse {
		m := mustLoadMuse(t, filepath.Join("testdata", "muse-int4"))
		c := m.c
		c.KVHeads = 4 // so that they can be cut from a trellis
		for i := range m.layers {
			y := &m.layers[i]
			y.k, y.v = f4Matrix(128, c.Hidden), f4Matrix(128, c.Hidden)
			y.keys, y.values = rows{width: 128}, rows{width: 128}
		}
		return m
	}
	m := small()
	c := m.c
	source := &loader{tensors: map[string]*tensor{}}
	put := func(name string, rows, cols int, x []float32, less float32) {
		var b []byte
		for _, v := range x {
			b = append(b, toBF16(v-less)...)
		}
		source.tensors[name+".weight"] = &tensor{dtype: "BF16", rows: rows, cols: cols, data: b}
	}
	for i := range m.layers {
		y, pre := &m.layers[i], "model.layers."+string(rune('0'+i))+"."
		for name, w := range map[string]*mat{"self_attn.q_proj": &y.q, "self_attn.gate_proj": &y.gate, "self_attn.k_proj": &y.k, "self_attn.v_proj": &y.v,
			"self_attn.o_proj": &y.o, "mlp.gate_proj": &y.open, "mlp.up_proj": &y.up, "mlp.down_proj": &y.down} {
			put(pre+name, w.rows, w.cols, w.floats(), 0)
		}
		for j, x := range [][]float32{y.before, y.after, y.beforeInner, y.afterDown} {
			put(pre+museNorms[j][1], 1, c.Hidden, x, 1)
		}
	}
	put("model.norm", 1, c.Hidden, m.norm, 0)

	r := rand.New(rand.NewPCG(1, 9))
	ids := make([]int, 8*1024)
	for i := range ids {
		ids[i] = r.IntN(c.Vocab)
	}
	dir := t.TempDir()
	k := &museMaker{c: c, source: source, teacher: m, index: index, segment: 1024, dir: filepath.Join(dir, "parts"),
		rates: slices.Repeat([][]int{{64, 64, 62, 62, 64}}, c.Layers)}
	if err := k.plan(ids); err != nil {
		t.Fatal(err)
	}
	if done, err := k.run(ids, time.Nanosecond); done || err != nil {
		t.Fatal("no time, and it is done: ", done, err)
	}
	if done, err := k.run(ids, 0); !done || err != nil {
		t.Fatal(done, err)
	}
	was := must(os.ReadFile(k.path(1)))(t)
	if err := os.Remove(k.path(1)); err != nil {
		t.Fatal(err)
	}
	if done, err := k.run(ids, 0); !done || err != nil {
		t.Fatal(done, err)
	}
	if !bytes.Equal(was, must(os.ReadFile(k.path(1)))(t)) {
		t.Error("a layer comes out another when the one before it was done earlier")
	}
	if err := k.plan(ids[1:]); err == nil {
		t.Error("it goes on with another text")
	}
	path := filepath.Join(dir, "a.basalt")
	if err := k.join(path); err != nil {
		t.Fatal(err)
	}
	wellFormed(t, path)
	if got := must(ratesOf(path, c))(t); !slices.EqualFunc(got, k.rates, slices.Equal) {
		t.Error("the pack has the rates ", got)
	}
	ours, theirs := small(), small()
	if err := ours.takeTrellis(path); err != nil {
		t.Fatal(err)
	}
	var dot, x2, y2 float64
	for _, id := range ids[:200] {
		x, y := must(ours.step(id, true))(t), must(theirs.step(id, true))(t)
		for j, v := range x {
			a, b := float64(v), float64(y[j])
			dot, x2, y2 = dot+a*b, x2+a*a, y2+b*b
		}
	}
	likeness := dot / math.Sqrt(x2*y2)
	t.Logf("likeness %.4f", likeness)
	if !(likeness > 0.98) {
		t.Error("the pack is of another model")
	}
}

// wellFormed holds a pack to what its format's own verifier asks of it, which is more than goin does.
func wellFormed(t *testing.T, path string) {
	t.Helper()
	data := must(os.ReadFile(path))(t)
	end := packHeader
	for i := range int(binary.LittleEndian.Uint32(data[12:])) {
		e := data[64+128*i:][:128]
		name, _, _ := strings.Cut(string(e[:64]), "\x00")
		from, size := int(binary.LittleEndian.Uint64(e[64:])), int(binary.LittleEndian.Uint64(e[72:]))
		if from%(2<<20) != 0 || from < end {
			t.Errorf("section %s begins at %d", name, from)
		}
		if sha256.Sum256(data[from:][:size]) != [32]byte(e[80:112]) {
			t.Errorf("section %s has another sum", name)
		}
		end = from + size
	}
	if end != len(data) {
		t.Errorf("the sections end at %d of %d bytes", end, len(data))
	}
	for name, x := range must(openPack(path))(t).tensors {
		if (x.Type >= packTrellis) != (x.Section == "stq") || x.Offset%256 != 0 {
			t.Errorf("%s is in section %s at %d", name, x.Section, x.Offset)
		}
	}
}

// TestLayerOver holds whole texts to one token after another.
func TestLayerOver(t *testing.T) {
	m := mustLoadMuse(t, filepath.Join("testdata", "muse-int4"))
	c, r := m.c, rand.New(rand.NewPCG(1, 3))
	for i := range m.layers {
		m.layers[i].window = min(m.layers[i].window, 20) // 0 is everything
	}
	m.taps = []int{c.Layers - 1}
	const n = 50
	x, want := make([]float32, n*c.Hidden), []float32{}
	for i := range n {
		id := r.IntN(c.Vocab)
		row := x[i*c.Hidden:][:c.Hidden]
		m.embed.row(id, row)
		rmsNorm(row, row, m.ones[:c.Hidden], c.Eps)
		must(m.step(id, false))(t)
		want = append(want, m.tapped...)
	}
	sizes := map[string]int{}
	for i := range m.layers {
		m.layerOver(&m.layers[i], x, func(inputs string, x []float32) { sizes[inputs] += len(x) })
	}
	var off, all float64
	for i, v := range want {
		off, all = off+float64((x[i]-v)*(x[i]-v)), all+float64(v*v)
	}
	if off > 1e-8*all {
		t.Errorf("the tokens are %v away", math.Sqrt(off/all))
	}
	for _, w := range c.matrices() {
		if sizes[w.inputs] != n*c.Layers*w.cols {
			t.Errorf("%s had %d inputs", w.inputs, sizes[w.inputs])
		}
	}
}
