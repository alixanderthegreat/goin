package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// The golden models are too narrow for the GPU's kernels, so these tests make their own: random, with every
// kind of layer. The CPU engine, which the golden models hold to the reference, says what is right.
const gpuConfig = `{"model_type": "qwen4_moe_text", "vocab_size": 96, "hidden_size": 64, "num_hidden_layers": 5,
	"layer_types": ["linear_attention", "linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
	"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "linear_conv_kernel_dim": 4,
	"linear_key_head_dim": 32, "linear_value_head_dim": 64, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
	"moe_intermediate_size": 32, "shared_expert_intermediate_size": 64, "num_experts": 8, "num_experts_per_tok": 3,
	"hc_count": 4, "hc_lowrank": 32, "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 32,
	"indexer_budget": 16, "indexer_compress_ratio": 4, "ple_layer_ids": [2], "ple_embed_dim": 64,
	"ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 4, "split_ngram_parts": 2, "rms_norm_eps": 1e-6,
	"hidden_act": "silu", "output_gate_type": "sigmoid", "eos_token_id": 95,
	"rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5,
	"mrope_section": [3, 3, 2], "mrope_interleaved": true}}`

// plainConfig is that of a plain model of the same sizes. It leaves the gate to hidden_act, as MiniCPM-o does.
var plainConfig = strings.NewReplacer(`"qwen4_moe_text"`, `"qwen3_5_moe_text"`, `"output_gate_type": "sigmoid", `, "",
	"indexed_attention", "full_attention").Replace(gpuConfig)

// plainSeed is the first seed that makes a plain model.
const plainSeed = 100

// eachKind runs a test for models of both kinds, with so many of a model's layers on each card. Each is a test by itself, so that
// it gives the card's memory back.
func eachKind(t *testing.T, layers [][]int, test func(t *testing.T, seed int, layers []int)) {
	for _, first := range []int{0, plainSeed} {
		for i, n := range layers {
			t.Run(fmt.Sprintf("seed %d", first+i), func(t *testing.T) { test(t, first+i, n) })
		}
	}
}

// makeModel writes such a model. The weights the GPU holds as int4 are ones that int4 holds exactly, so that
// the CPU's f32 products have the same answers.
func makeModel(t *testing.T, seed uint64) string {
	t.Helper()
	dir := t.TempDir()
	text, size := gpuConfig, 1.5
	if seed >= plainSeed { // larger weights would make rounding differ by more than the tests allow
		text, size = plainConfig, 0.6
	}
	if seed%2 == 1 { // the other gate, and the sizes that some kernels are only for
		text = strings.NewReplacer(`"output_gate_type": "sigmoid"`, `"output_gate_type": "silu"`,
			`"linear_key_head_dim": 32, "linear_value_head_dim": 64`, `"linear_key_head_dim": 128, "linear_value_head_dim": 128`).Replace(text)
	}
	write(t, filepath.Join(dir, "config.json"), []byte(text))
	c, err := readConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(seed, 0))
	header, data := map[string]any{}, []byte(nil)
	add := func(name, dtype string, rows, cols int, b []byte) {
		header[name] = map[string]any{"dtype": dtype, "shape": []int{rows, cols}, "data_offsets": []int{len(data), len(data) + len(b)}}
		data = append(data, b...)
	}
	fill := func(name string, rows, cols int, q4 bool, value func() float64) {
		var b []byte
		x := make([]float32, cols)
		for range rows {
			for i := range x {
				x[i] = float32(value())
			}
			if q4 {
				packed := make([]byte, q4RowBytes(cols))
				packQ4(packed, x)
				for g := range groupsOf(cols) {
					scale := fromF16(toF16(math.Float32frombits(le32(packed[4*g:]))))
					binary.LittleEndian.PutUint32(packed[4*g:], math.Float32bits(scale))
				}
				m := mat{rows: 1, cols: cols, q4: packed}
				m.row(0, x)
			}
			for _, v := range x {
				b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
			}
		}
		add(name, "F32", rows, cols, b)
	}
	matrix := func(name string, rows, cols int, q4 bool) {
		fill(name, rows, cols, q4, func() float64 { return r.NormFloat64() * size / math.Sqrt(float64(cols)) })
	}
	vector := func(name string, n int, mean, spread float64) {
		fill(name, 1, n, false, func() float64 { return mean + spread*r.NormFloat64() })
	}
	ints := func(name string, x ...int64) {
		var b []byte
		for _, v := range x {
			b = binary.LittleEndian.AppendUint64(b, uint64(v))
		}
		add(name, "I64", 1, len(x), b)
	}
	streams := c.Streams * c.Hidden
	hyper := func(at, plain string, inject bool) {
		if c.plain {
			vector(plain+"weight", c.Hidden, 0, 0.3)
			return
		}
		vector(at+"hc_norm.weight", streams, 0, 0.3)
		matrix(at+"input_mix_weight_down.weight", c.LowRank, streams, true)
		matrix(at+"input_mix_weight_up.weight", streams, c.LowRank, true)
		if inject {
			matrix(at+"block_inject_weight.weight", c.Streams, streams, false)
		}
	}

	fill("model.embed_tokens.weight", c.Vocab, c.Hidden, false, func() float64 { return r.NormFloat64() / 2 })
	matrix("lm_head.weight", c.Vocab, c.Hidden, true)
	hyper("model.hyper_connection_mixer.", "model.norm.", false)
	keys, values, heads := c.LinKeyHeads*c.LinKeyDim, c.LinValueHeads*c.LinValueDim, c.Heads*c.HeadDim
	layer := func(at, kind string) {
		hyper(at+"attn_hyper_connection.", at+"input_layernorm.", true)
		hyper(at+"mlp_hyper_connection.", at+"post_attention_layernorm.", true)
		if kind == "linear_attention" {
			l := at + "linear_attn."
			matrix(l+"in_proj_qkv.weight", 2*keys+values, c.Hidden, true)
			matrix(l+"in_proj_z.weight", values, c.Hidden, true)
			matrix(l+"in_proj_a.weight", c.LinValueHeads, c.Hidden, false)
			matrix(l+"in_proj_b.weight", c.LinValueHeads, c.Hidden, false)
			matrix(l+"out_proj.weight", c.Hidden, values, true)
			matrix(l+"conv1d.weight", 2*keys+values, c.LinConv, false)
			fill(l+"A_log", 1, c.LinValueHeads, false, func() float64 { return math.Log(0.01 + 15.99*r.Float64()) })
			vector(l+"dt_bias", c.LinValueHeads, -3, 1)
			vector(l+"norm.weight", c.LinValueDim, 1, 0.3)
		} else {
			a := at + "self_attn."
			matrix(a+"q_proj.weight", 2*heads, c.Hidden, true)
			matrix(a+"k_proj.weight", c.KVHeads*c.HeadDim, c.Hidden, true)
			matrix(a+"v_proj.weight", c.KVHeads*c.HeadDim, c.Hidden, true)
			matrix(a+"o_proj.weight", c.Hidden, heads, true)
			if !c.plain {
				matrix(a+"indexer.index_qk_proj.weight", (c.IndexHeads+1)*c.IndexDim, c.Hidden, false)
			}
			vector(a+"q_norm.weight", c.HeadDim, 0, 0.3)
			vector(a+"k_norm.weight", c.HeadDim, 0, 0.3)
			if !c.plain {
				vector(a+"indexer.q_layernorm.weight", c.IndexDim, 0, 0.3)
				vector(a+"indexer.k_layernorm.weight", c.IndexDim, 0, 0.3)
			}
		}
		if !c.plain && at == "model.layers."+strconv.Itoa(c.PLELayers[0]-1)+"." {
			p, n := at+"ple.", (c.NGram-1)*c.NGramHeads
			const each = 25
			var offsets, sizes []int64
			for h := range n {
				offsets, sizes = append(offsets, int64(h*each)), append(sizes, each)
			}
			ints(p+"ple_embedding.layer_multipliers", 1000003, 7368787, 15485863)
			ints(p+"ple_embedding.ngram_heads_offsets", offsets...)
			ints(p+"ple_embedding.ngram_heads_vocab_sizes", sizes...)
			for s := range c.NGramShards {
				fill(fmt.Sprintf("%sple_embedding.ngram_embedding.shard_%d.weight", p, s), n*each/c.NGramShards, c.PLEDim/n, false,
					func() float64 { return r.NormFloat64() / 2 })
			}
			matrix(p+"key_proj.weight", streams, c.PLEDim, false)
			matrix(p+"value_proj.weight", c.Hidden, c.PLEDim, false)
			vector(p+"norm_key.weight", streams, 0, 0.3)
			vector(p+"norm_query.weight", streams, 0, 0.3)
			vector(p+"norm_conv.weight", streams, 0, 0.3)
			matrix(p+"conv1d.weight", streams, c.PLEConv, false)
		}
		matrix(at+"mlp.gate.weight", c.Experts, c.Hidden, false)
		matrix(at+"mlp.shared_expert_gate.weight", 1, c.Hidden, false)
		matrix(at+"mlp.experts.gate_up_proj", c.Experts*2*c.ExpertDim, c.Hidden, true)
		matrix(at+"mlp.experts.down_proj", c.Experts*c.Hidden, c.ExpertDim, true)
		matrix(at+"mlp.shared_expert.gate_proj.weight", c.SharedDim, c.Hidden, true)
		matrix(at+"mlp.shared_expert.up_proj.weight", c.SharedDim, c.Hidden, true)
		matrix(at+"mlp.shared_expert.down_proj.weight", c.Hidden, c.SharedDim, true)
	}
	for i, kind := range c.LayerTypes {
		layer("model.layers."+strconv.Itoa(i)+".", kind)
	}
	if !c.plain {
		matrix("mtp.fc_embedding.weight", c.Hidden, c.Hidden, false)
		matrix("mtp.fc_hidden.weight", c.Hidden, c.Hidden, false)
		vector("mtp.pre_fc_norm_embedding.weight", c.Hidden, 0, 0.3)
		vector("mtp.pre_fc_norm_hidden.weight", streams, 0, 0.3)
		layer("mtp.layers.0.", "indexed_attention")
		hyper("mtp.hyper_connection_mixer.", "", false)
	}
	names, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	for len(names)%8 != 0 {
		names = append(names, ' ')
	}
	file := append(binary.LittleEndian.AppendUint64(nil, uint64(len(names))), names...)
	write(t, filepath.Join(dir, "model.safetensors"), append(file, data...))
	return dir
}

func TestF16(t *testing.T) {
	for h := range uint16(0x7c00) {
		if got := toF16(fromF16(h)); got != h {
			t.Fatalf("%#04x became %#04x", h, got)
		}
		if got := toF16(-fromF16(h)); got != h|0x8000 {
			t.Fatalf("-%#04x became %#04x", h, got)
		}
		next := fromF16(h + 1)
		if h+1 == 0x7c00 {
			next = 65536
		}
		even := h + h&1
		if got := toF16((fromF16(h) + next) / 2); got != even {
			t.Fatalf("halfway above %#04x became %#04x", h, got)
		}
	}
}

func testIDs(c *config, n int, seed uint64) []int {
	r := rand.New(rand.NewPCG(seed, 1))
	ids := make([]int, n)
	for i := range ids {
		ids[i] = r.IntN(c.Vocab)
	}
	ids[9], ids[40], ids[41] = c.eos[0], c.eos[0], c.eos[0]
	return ids
}

// card gives the GPU to test on. The tests must be told which: it may be busy with something that matters.
func card(t testing.TB) int {
	t.Helper()
	index, err := strconv.Atoi(os.Getenv("GOIN_TEST_GPU"))
	if err != nil {
		t.Skip("GOIN_TEST_GPU doesn't name a card")
	}
	return index
}

// mustGPUs gives a sequence with a pool to itself. Its prompts are read in batches if rows isn't 0.
func mustGPUs(t *testing.T, m *model, cards, layers []int, size int, exact bool, rows int, fast bool) *seq {
	t.Helper()
	q := mustSeqs(t, m, cards, layers, size, size, exact, rows, fast, 1)[0]
	q.placeAll()
	return q
}

func mustSeqs(t *testing.T, m *model, cards, layers []int, size, pool int, exact bool, rows int, fast bool, n int) (all []*seq) {
	t.Helper()
	g, err := newGPUs(m, cards, layers, size, pool, exact)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := g.close(); err != nil {
			t.Error(err)
		}
	})
	if rows > 0 {
		if err := g.batches(rows, fast); err != nil {
			t.Fatal(err)
		}
	}
	for range n {
		q, err := g.open()
		if err != nil {
			t.Fatal(err)
		}
		all = append(all, q)
	}
	return all
}

// TestMakeModel checks the generated model on the CPU alone, so that it's tried on every machine.
func TestMakeModel(t *testing.T) {
	for _, seed := range []uint64{1, plainSeed} {
		m := mustLoad(t, makeModel(t, seed))
		if err := fits(m.c); err != nil {
			t.Fatal(err)
		}
		picks := map[int]bool{}
		for _, id := range testIDs(m.c, 100, 1) {
			logits := mustStep(t, m, id)
			for _, x := range logits {
				if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
					t.Fatal("a logit isn't a number")
				}
			}
			picks[argmax(logits)] = true
		}
		if len(picks) < 10 {
			t.Errorf("only %d different first choices: too dull a model to test with", len(picks))
		}
	}
}

// gpuDiffers steps both engines through the same tokens. It gives the largest difference between their logits,
// and how many positions have another first choice.
func gpuDiffers(t *testing.T, g *seq, cpu *model, ids []int) (worst float64, wrong int) {
	t.Helper()
	for i, id := range ids {
		want := mustStep(t, cpu, id)
		got, err := g.step(id, true)
		if err != nil {
			t.Fatalf("token %d: %v", i, err)
		}
		for j, w := range want {
			d := math.Abs(float64(got[j]) - float64(w))
			if math.IsNaN(d) {
				d = math.Inf(1)
			}
			worst = max(worst, d)
		}
		if argmax(got) != argmax(want) {
			wrong++
		}
	}
	return worst, wrong
}

// TestGPU compares every logit with the CPU engine's, over enough tokens to overflow the attention's budget
// many times, and then again after a reset. The layers are on one card, or in parts as if on several.
func TestGPU(t *testing.T) {
	index := card(t)
	eachKind(t, [][]int{{5}, {5}, {2, 3}, {1, 3, 1}}, func(t *testing.T, seed int, layers []int) {
		dir := makeModel(t, uint64(seed))
		cards := slices.Repeat([]int{index}, len(layers))
		g := mustGPUs(t, mustLoad(t, dir), cards, layers, 300, true, 0, false)
		for round := range uint64(2) {
			cpu := mustLoad(t, dir)
			worst, wrong := gpuDiffers(t, g, cpu, testIDs(cpu.c, 300, 10*uint64(seed)+round))
			t.Logf("layers %v, round %d: largest difference %.3g, %d other first choices", layers, round, worst, wrong)
			if worst > tolerance {
				t.Errorf("layers %v, round %d: logits differ by %v", layers, round, worst)
			}
			if err := g.reset(); err != nil {
				t.Fatal(err)
			}
		}
	})
}

// TestGPUBites changes one weight of each kind of block and expects the comparison to fail.
func TestGPUBites(t *testing.T) {
	index := card(t)
	of := map[uint64][]string{
		0: {"model.layers.0.linear_attn.in_proj_z.weight", "model.layers.1.ple.value_proj.weight",
			"model.layers.2.self_attn.v_proj.weight", "model.layers.4.self_attn.indexer.index_qk_proj.weight",
			"model.layers.3.mlp.shared_expert.up_proj.weight", "model.hyper_connection_mixer.input_mix_weight_up.weight"},
		plainSeed: {"model.layers.0.linear_attn.in_proj_z.weight", "model.layers.2.self_attn.v_proj.weight",
			"model.layers.3.mlp.shared_expert.up_proj.weight", "model.layers.4.post_attention_layernorm.weight", "model.norm.weight"},
	}
	bites := func(seed uint64, name string) {
		cpu, dir := mustLoad(t, makeModel(t, seed)), makeModel(t, seed) // two files, as a loaded model is a view of its own
		l, err := open(dir)
		if err != nil {
			t.Fatal(err)
		}
		at := l.tensors[name].offset
		edit(t, filepath.Join(dir, "model.safetensors"), func(b []byte) []byte {
			b = slices.Clone(b)
			w := math.Float32frombits(binary.LittleEndian.Uint32(b[at:]))
			binary.LittleEndian.PutUint32(b[at:], math.Float32bits(w+0.3))
			return b
		})
		g := mustGPUs(t, mustLoad(t, dir), []int{index}, []int{5}, 100, true, 0, false)
		worst, _ := gpuDiffers(t, g, cpu, testIDs(cpu.c, 100, 0))
		t.Logf("%s: %.3g", name, worst)
		if worst <= 10*tolerance {
			t.Errorf("%s: a changed weight moved the logits by only %v", name, worst)
		}
	}
	for seed, names := range of {
		for _, name := range names {
			bites(seed, name)
		}
	}
}

// TestGPUQuantized runs the kernels that real use does. Rounding every vector to int8 moves the logits, so
// this holds them only to being close to the CPU's.
func TestGPUQuantized(t *testing.T) {
	index := card(t)
	for _, seed := range []uint64{0, 1, 2, plainSeed, plainSeed + 1} {
		dir := makeModel(t, seed)
		cpu := mustLoad(t, dir)
		g := mustGPUs(t, mustLoad(t, dir), []int{index}, []int{5}, 300, false, 0, false)
		var dot, a, b float64
		same, n := 0, 300
		for i, id := range testIDs(cpu.c, n, seed) {
			want := mustStep(t, cpu, id)
			got, err := g.step(id, true)
			if err != nil {
				t.Fatalf("token %d: %v", i, err)
			}
			for j, w := range want {
				dot, a, b = dot+float64(w)*float64(got[j]), a+float64(w)*float64(w), b+float64(got[j])*float64(got[j])
			}
			if argmax(got) == argmax(want) {
				same++
			}
		}
		cosine := dot / math.Sqrt(a*b)
		t.Logf("seed %d: cosine %.6f, %d of %d first choices the same", seed, cosine, same, n)
		if !(cosine > 0.99) {
			t.Errorf("seed %d: cosine %v", seed, cosine)
		}
	}
}
