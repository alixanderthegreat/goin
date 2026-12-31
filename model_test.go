package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const tolerance = 1e-4

type golden struct {
	IDs    []int       `json:"ids"`
	Next   []int       `json:"next"`
	Logits [][]float32 `json:"logits"`
}

var fixtures = []string{"sparse", "shapes", "plain"}

func readGolden(t *testing.T, name string) (g golden) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", name, "golden.json"))
	if err == nil {
		err = json.Unmarshal(data, &g)
	}
	if err != nil {
		t.Fatal(err)
	}
	if len(g.IDs) == 0 || len(g.Logits) != len(g.IDs) || len(g.Next) != 12 {
		t.Fatalf("%s: an incomplete golden.json", name)
	}
	return g
}

func mustLoad(t *testing.T, dir string) *model {
	t.Helper()
	m, err := load(dir)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func mustStep(t *testing.T, m *model, id int) []float32 {
	t.Helper()
	logits, err := m.step(id, true)
	if err != nil {
		t.Fatal(err)
	}
	return logits
}

// compare feeds the ids one at a time. It gives the largest difference from the golden logits, and how many
// positions have another first choice.
func compare(t *testing.T, m *model, g golden) (worst float64, wrong int) {
	t.Helper()
	for i, id := range g.IDs {
		got := mustStep(t, m, id)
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
		if argmax(got) != argmax(g.Logits[i]) {
			wrong++
		}
	}
	return worst, wrong
}

func checkGolden(t *testing.T, m *model, g golden) {
	t.Helper()
	worst, wrong := compare(t, m, g)
	t.Logf("%d positions, largest logit difference %.3g", len(g.IDs), worst)
	if worst > tolerance || wrong > 0 {
		t.Errorf("largest difference %v, %d positions with another first choice", worst, wrong)
	}
	next := []int{argmax(m.logits)}
	for len(next) < len(g.Next) {
		next = append(next, argmax(mustStep(t, m, next[len(next)-1])))
	}
	if !slices.Equal(next, g.Next) {
		t.Errorf("made %v, want %v", next, g.Next)
	}
}

func TestGolden(t *testing.T) {
	for _, name := range fixtures {
		t.Run(name, func(t *testing.T) {
			checkGolden(t, mustLoad(t, filepath.Join("testdata", name)), readGolden(t, name))
		})
	}
}

// copyModel gives a private copy of a testdata model, to damage.
func copyModel(t *testing.T, name string) string {
	t.Helper()
	dir := t.TempDir()
	for _, f := range []string{"config.json", "model.safetensors"} {
		data, err := os.ReadFile(filepath.Join("testdata", name, f))
		if err != nil {
			t.Fatal(err)
		}
		write(t, filepath.Join(dir, f), data)
	}
	return dir
}

func write(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0o666); err != nil {
		t.Fatal(err)
	}
}

func edit(t *testing.T, path string, change func([]byte) []byte) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	write(t, path, change(data))
}

// TestGoldenBites changes one weight of one matrix and expects the comparison to fail.
func TestGoldenBites(t *testing.T) {
	for model, name := range map[string]string{
		"sparse": "model.layers.0.linear_attn.in_proj_qkv.weight",
		"plain":  "model.layers.2.self_attn.q_proj.weight",
	} {
		dir := copyModel(t, model)
		l, err := open(dir)
		if err != nil {
			t.Fatal(err)
		}
		weight := l.tensors[name]
		edit(t, filepath.Join(dir, "model.safetensors"), func(b []byte) []byte {
			at := b[weight.offset:]
			if weight.dtype == "BF16" { // the upper half of an f32
				w := math.Float32frombits(uint32(binary.LittleEndian.Uint16(at)) << 16)
				binary.LittleEndian.PutUint16(at, uint16(math.Float32bits(w+0.1)>>16))
			} else {
				w := math.Float32frombits(binary.LittleEndian.Uint32(at))
				binary.LittleEndian.PutUint32(at, math.Float32bits(w+0.1))
			}
			return b
		})
		if worst, _ := compare(t, mustLoad(t, dir), readGolden(t, model)); worst <= tolerance {
			t.Errorf("%s: a changed weight moved the logits by only %v", model, worst)
		}
	}
}

func TestPack(t *testing.T) {
	for _, name := range append([]string{"pictures"}, fixtures...) {
		t.Run(name, func(t *testing.T) {
			src, dst := filepath.Join("testdata", name), filepath.Join(t.TempDir(), "packed")
			if err := pack(src, dst); err != nil {
				t.Fatal(err)
			}
			before, err := open(src)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := newModel(before); err != nil {
				t.Fatal(err)
			}
			after, err := open(dst)
			if err != nil {
				t.Fatal(err)
			}
			packed, err := newModel(after)
			if err != nil {
				t.Fatal(err)
			}
			parts := before.parts()
			if len(after.tensors) != len(before.plan)+len(parts) || (len(parts) > 0) != before.c.plain {
				t.Errorf("%d tensors packed, want %d and %d of other parts", len(after.tensors), len(before.plan), len(parts))
			}
			for _, name := range parts {
				if x, y := before.tensors[name], after.tensors[name]; y == nil || x.dtype != y.dtype || !bytes.Equal(x.data, y.data) {
					t.Errorf("%s isn't as it was", name)
				}
			}
			for i, p := range before.plan {
				checkPacked(t, p, after.plan[i], after.tensors[p.name])
			}

			for _, m := range matrices(packed) {
				checkProduct(t, m)
			}
			if err := run(dst, "3", []string{"1", "2"}, ""); err != nil {
				t.Error(err)
			}

			kept, _ := os.ReadFile(filepath.Join(dst, "model.safetensors"))
			if err := pack(src, dst); err == nil {
				t.Error("packed over an existing file")
			}
			if now, _ := os.ReadFile(filepath.Join(dst, "model.safetensors")); !slices.Equal(now, kept) {
				t.Error("the refused pack changed the file")
			}
		})
	}
}

// matrices lists the model's Q4 matrices.
func matrices(m *model) []*mat {
	all := []*mat{&m.head}
	if !m.c.plain {
		all = append(all, &m.mixer.down, &m.mixer.up, &m.ple.key, &m.ple.value)
	}
	for i := range m.layers {
		y := &m.layers[i]
		if !m.c.plain {
			all = append(all, &y.attnMix.down, &y.attnMix.up, &y.moeMix.down, &y.moeMix.up)
		}
		for e := range y.gate {
			all = append(all, &y.gate[e], &y.up[e], &y.down[e])
		}
		if n := y.lin; n != nil {
			all = append(all, &n.qkv, &n.z, &n.o)
		} else {
			all = append(all, &y.attn.q, &y.attn.k, &y.attn.v, &y.attn.o)
			if !m.c.plain {
				all = append(all, &y.attn.index)
			}
		}
	}
	return all
}

// checkProduct compares m times a vector with the sum in f64. The one error allowed is the 8-bit rounding of
// the vector: at most half a step for each weight.
func checkProduct(t *testing.T, m *mat) {
	t.Helper()
	x, y, row := newVec(m.cols), make([]float32, m.rows), make([]float32, m.cols)
	for i := range x.f {
		x.f[i] = float32(math.Sin(float64(i*i + 1)))
	}
	x.quantize()
	m.mul(x, y)
	for i := range y {
		m.row(i, row)
		var want, limit float64
		for j, w := range row {
			want += float64(w) * float64(x.f[j])
			limit += math.Abs(float64(w)) * float64(x.s[j/group]) * 0.501
		}
		if off := math.Abs(float64(y[i]) - want); !(off <= limit) {
			t.Fatalf("row %d of %dx%d: %v, want %v within %v", i, m.rows, m.cols, y[i], want, limit)
		}
	}
}

// checkPacked compares one tensor's packed form with the original.
func checkPacked(t *testing.T, want, got planned, stored *tensor) {
	t.Helper()
	dtype := map[bool]string{true: "Q4", false: "BF16"}[want.q4]
	if want.ints != nil {
		dtype = "I64"
	}
	if stored == nil || stored.dtype != dtype {
		t.Fatalf("%s: stored as %v, want %s", want.name, stored, dtype)
	}
	if want.ints != nil {
		if !slices.Equal(want.ints, got.ints) {
			t.Errorf("%s changed", want.name)
		}
		return
	}
	row := 0
	for _, m := range want.parts {
		x, y := make([]float32, m.cols), make([]float32, m.cols)
		for i := range m.rows {
			m.row(i, x)
			got.parts[0].row(row, y)
			for j := range x {
				off := math.Abs(float64(x[j] - y[j]))
				limit := math.Abs(float64(x[j])) / 256
				if want.q4 {
					g := got.parts[0].q4[row*q4RowBytes(m.cols):]
					scale := math.Float32frombits(binary.LittleEndian.Uint32(g[j/group*4:]))
					limit = math.Abs(float64(scale)) * 0.50001
					if x[j]/scale > 7.5 { // the clamp at +7
						limit *= 2
					}
				}
				if off > limit {
					t.Fatalf("%s, row %d, column %d: %v became %v", want.name, row, j, x[j], y[j])
				}
			}
			row++
		}
	}
	if row != got.parts[0].rows {
		t.Errorf("%s: %d rows, want %d", want.name, got.parts[0].rows, row)
	}
}

// A packed model finds its n-gram table when the folder that holds both has moved, also if it was packed through a link.
func TestPackMoves(t *testing.T) {
	base := t.TempDir()
	was, is := filepath.Join(base, "was"), filepath.Join(base, "deep", "er", "is")
	for _, dir := range []string{filepath.Join(was, "in"), filepath.Dir(is)} {
		if err := os.MkdirAll(dir, 0o777); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Rename(copyModel(t, "sparse"), filepath.Join(was, "whole")); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(base, "link")
	if err := os.Symlink(filepath.Join(was, "in"), link); err != nil {
		t.Fatal(err)
	}
	if err := pack(filepath.Join(was, "whole"), filepath.Join(link, "packed")); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(was, is); err != nil {
		t.Fatal(err)
	}
	if _, err := load(filepath.Join(is, "in", "packed")); err != nil {
		t.Error(err)
	}
}

// TestPackedRow checks the packed form of one row byte by byte against the spec's description.
func TestPackedRow(t *testing.T) {
	x := make([]float32, 34)
	x[0], x[1], x[17], x[31], x[32], x[33] = -8, 3, 7, 8, 2, -1
	row := make([]byte, q4RowBytes(len(x)))
	packQ4(row, x)
	want := make([]byte, 40)
	binary.LittleEndian.PutUint32(want[0:], math.Float32bits(1))
	binary.LittleEndian.PutUint32(want[4:], math.Float32bits(-0.25))
	for i := 8; i < 40; i++ {
		want[i] = 0x88
	}
	want[8], want[9], want[23] = 0x80, 0xfb, 0xf8 // codes 0; 11 and 15; 15 by the clamp
	want[24], want[25] = 0x80, 0x8c
	if !slices.Equal(row, want) {
		t.Errorf("got  %x\nwant %x", row, want)
	}
}

// TestFused loads experts stored as one tensor, with "language_model." in every name.
func TestFused(t *testing.T) {
	dir := copyModel(t, "sparse")
	l, err := open(dir)
	if err != nil {
		t.Fatal(err)
	}
	m, err := newModel(l)
	if err != nil {
		t.Fatal(err)
	}
	type entry struct {
		Dtype   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	header, body := map[string]entry{}, []byte(nil)
	add := func(name, dtype string, shape []int, data []byte) {
		if rest, ok := strings.CutPrefix(name, "model."); ok {
			name = "model.language_model." + rest
		}
		header[name] = entry{dtype, shape, [2]int{len(body), len(body) + len(data)}}
		body = append(body, data...)
	}
	for _, p := range l.plan {
		if len(p.parts) > 1 {
			var data []byte
			for _, m := range p.parts {
				for _, v := range m.f {
					data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
				}
			}
			n := m.c.Experts
			add(p.name, "F32", []int{n, len(p.parts) * p.parts[0].rows / n, p.parts[0].cols}, data)
		}
	}
	for name, x := range l.tensors {
		if !strings.Contains(name, "mlp.experts.") {
			add(name, x.dtype, []int{x.rows, x.cols}, x.data)
		}
	}
	add("model.visual.pos_embed.weight", "F32", []int{1}, make([]byte, 4))
	add("mtp.something_else.weight", "F32", []int{1}, make([]byte, 4))
	text, _ := json.Marshal(header)
	file := append(binary.LittleEndian.AppendUint64(nil, uint64(len(text))), text...)
	fused := t.TempDir()
	write(t, filepath.Join(fused, "model.safetensors"), append(file, body...))
	conf, _ := os.ReadFile(filepath.Join(dir, "config.json"))
	write(t, filepath.Join(fused, "config.json"), []byte(`{"model_type": "qwen4_moe", "text_config": `+string(conf)+"}"))
	if worst, wrong := compare(t, mustLoad(t, fused), readGolden(t, "sparse")); worst > tolerance || wrong > 0 {
		t.Errorf("largest difference %v, %d other first choices", worst, wrong)
	}
}

func TestTokenRange(t *testing.T) {
	m := mustLoad(t, "testdata/sparse")
	for _, id := range []int{-1, m.c.Vocab, math.MaxInt} {
		if _, err := m.step(id, true); err == nil {
			t.Errorf("token %d was accepted", id)
		}
	}
	// A refused token leaves no trace.
	g := readGolden(t, "sparse")
	if worst, _ := compare(t, m, g); worst > tolerance {
		t.Errorf("logits differ by %v after refused tokens", worst)
	}
}

func TestDamage(t *testing.T) {
	const config, weights, table = "config.json", "model.safetensors", "ngram.txt"
	replace := func(old, new string) func([]byte) []byte {
		return func(b []byte) []byte {
			if !strings.Contains(string(b), old) {
				t.Fatalf("nothing to replace: %s", old)
			}
			return []byte(strings.Replace(string(b), old, new, 1))
		}
	}
	// Each case is a file, what happens to it (nil: it is missing), and a word the error must have.
	for name, c := range map[string]struct {
		file   string
		change func([]byte) []byte
		says   string
	}{
		"no config":         {config, nil, config},
		"config cut":        {config, func(b []byte) []byte { return b[:len(b)/2] }, config},
		"setting missing":   {config, replace(`"hidden_size"`, `"hidden_sizes"`), "hidden_size"},
		"setting negative":  {config, replace(`"num_experts": 8`, `"num_experts": -8`), "num_experts"},
		"unsupported act":   {config, replace(`"silu"`, `"gelu"`), "hidden_act"},
		"unsupported rope":  {config, replace(`"rope_type": "default"`, `"rope_type": "yarn"`), "rope_type"},
		"unsupported layer": {config, replace(`"linear_attention"`, `"sliding_attention"`), "sliding"},
		"other shape":       {config, replace(`"hc_lowrank": 16`, `"hc_lowrank": 17`), "17"},
		"no weights":        {weights, nil, "safetensors"},
		"weights empty":     {weights, func(b []byte) []byte { return nil }, "empty"},
		"weights tiny":      {weights, func(b []byte) []byte { return b[:5] }, "header"},
		"weights cut":       {weights, func(b []byte) []byte { return b[:len(b)-1000] }, "outside the file"},
		"header cut":        {weights, func(b []byte) []byte { return b[:500] }, "header"},
		"header length":     {weights, func(b []byte) []byte { return slices.Concat(slices.Repeat([]byte{255}, 8), b[8:]) }, "header"},
		"header garbage":    {weights, func(b []byte) []byte { b[20] = 0; return b }, "damaged"},
		"tensor missing":    {weights, replace("lm_head.weight", "lm_head.w8ight"), "lm_head.weight"},
		"dtype unknown":     {weights, replace(`"F32"`, `"F64"`), "F64"},
		"dtype narrower":    {weights, replace(`"F32"`, `"F16"`), "F16"},
		"sizes disagree":    {weights, replace(`"F32"`, `"I64"`), "bytes"},
		"extra tensor": {weights, func(b []byte) []byte {
			const extra = `{"lm_head.bias":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},`
			n := binary.LittleEndian.Uint64(b) + uint64(len(extra)-1)
			return slices.Concat(binary.LittleEndian.AppendUint64(nil, n), []byte(extra), b[9:])
		}, "lm_head.bias"},
		"table garbage":   {table, func(b []byte) []byte { return []byte("hello\n") }, "line 1"},
		"table empty":     {table, func(b []byte) []byte { return nil }, "line 1"},
		"table short":     {table, func(b []byte) []byte { return b[:strings.IndexByte(string(b), '\n')+1] }, "pieces"},
		"table offset":    {table, replace("\t310\t", "\t99999999\t"), "past the end"},
		"table negative":  {table, replace("\t310\t", "\t-310\t"), "line 1"},
		"table file gone": {table, replace("model.safetensors", "gone.safetensors"), "gone"},
		"table missing":   {table, nil, "shard_0"},
	} {
		t.Run(name, func(t *testing.T) {
			dir := copyModel(t, "sparse")
			if c.file == table {
				src := dir
				dir = filepath.Join(t.TempDir(), "packed")
				if err := pack(src, dir); err != nil {
					t.Fatal(err)
				}
			}
			path := filepath.Join(dir, c.file)
			if c.change == nil {
				os.Remove(path)
			} else {
				edit(t, path, c.change)
			}
			if _, err := load(dir); err == nil || !strings.Contains(err.Error(), c.says) {
				t.Errorf("got error %v, want one about %q", err, c.says)
			}
			out := filepath.Join(t.TempDir(), "out")
			if err := pack(dir, out); err == nil {
				t.Error("packed without an error")
			}
			if _, err := os.Stat(filepath.Join(out, weights)); err == nil {
				t.Error("the failed pack left a model file")
			}
		})
	}
	if _, err := load(filepath.Join(t.TempDir(), "nowhere")); err == nil {
		t.Error("loaded a folder that doesn't exist")
	}
}

// TestPlainRefuses changes a setting of the plain model that this engine would otherwise get wrong without a word.
func TestPlainRefuses(t *testing.T) {
	for _, c := range [][3]string{
		{`"qwen3_5_moe_text"`, `"qwen3_5_text"`, "model_type qwen3_5_text"},
		{`"silu"`, `"gelu"`, "hidden_act"},
		{`"num_experts": 8`, `"num_experts": 9`, "calls for 9x48"},
	} {
		dir := copyModel(t, "plain")
		edit(t, filepath.Join(dir, "config.json"), func(b []byte) []byte {
			if !strings.Contains(string(b), c[0]) {
				t.Fatalf("nothing to replace: %s", c[0])
			}
			return []byte(strings.Replace(string(b), c[0], c[1], 1))
		})
		if _, err := load(dir); err == nil || !strings.Contains(err.Error(), c[2]) {
			t.Errorf("%s: got error %v, want one about %q", c[1], err, c[2])
		}
	}
}

func TestKthLargest(t *testing.T) {
	x := []float32{3, 0, 0, 7, 1, 0, 7, 2, 5, 0}
	sorted := slices.Clone(x)
	slices.SortFunc(sorted, func(a, b float32) int { return int(b - a) })
	for k := 1; k <= len(x); k++ {
		if got := kthLargest(slices.Clone(x), k); got != sorted[k-1] {
			t.Errorf("k = %d: %v, want %v", k, got, sorted[k-1])
		}
	}
}

// TestLookup compares the n-gram features of tokens looked up together with those of one at a time, with end tokens and a
// picture's among them.
func TestLookup(t *testing.T) {
	dir := makeModel(t, 3)
	one, many := mustLoad(t, dir), mustLoad(t, dir)
	c, width := one.c, one.c.PLEDim
	ids := testIDs(c, 200, 5)
	for i := 7; i < len(ids); i += 11 {
		ids[i] = c.eos[0]
	}
	ids[50] = firstPicture
	var want []float32
	for _, id := range ids {
		one.ple.lookup([]int{id}, one.ple.found.f)
		want = append(want, one.ple.found.f...)
	}
	many.ple.expect(many.ple.after(many.ple.recent, ids), c.NGram-1, func() bool { return false }) // changes nothing
	got := make([]float32, len(want))
	for at, n := 0, 1; at < len(ids); n *= 3 {
		n = min(n, len(ids)-at)
		many.ple.lookup(ids[at:at+n], got[at*width:])
		at += n
	}
	if !slices.Equal(got, want) || !slices.Equal(one.ple.recent, many.ple.recent) {
		t.Error("tokens looked up together have other features")
	}
	if slices.Equal(want[:width], want[width:2*width]) {
		t.Error("every token has the same features")
	}
}
