package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"unsafe"
)

// These two are the same text model: MiniCPM-o's config.json names it in a field of its own.
const (
	plainType = "qwen3_5_moe_text"
	omniType  = "minicpmo"
)

type config struct {
	ModelType      string          `json:"model_type"`
	TextType       string          `json:"text_model_type"`
	Vocab          int             `json:"vocab_size"`
	Hidden         int             `json:"hidden_size"`
	Layers         int             `json:"num_hidden_layers"`
	LayerTypes     []string        `json:"layer_types"`
	Heads          int             `json:"num_attention_heads"`
	KVHeads        int             `json:"num_key_value_heads"`
	HeadDim        int             `json:"head_dim"`
	LinConv        int             `json:"linear_conv_kernel_dim"`
	LinKeyDim      int             `json:"linear_key_head_dim"`
	LinValueDim    int             `json:"linear_value_head_dim"`
	LinKeyHeads    int             `json:"linear_num_key_heads"`
	LinValueHeads  int             `json:"linear_num_value_heads"`
	ExpertDim      int             `json:"moe_intermediate_size"`
	SharedDim      int             `json:"shared_expert_intermediate_size"`
	Experts        int             `json:"num_experts"`
	Active         int             `json:"num_experts_per_tok"`
	NormTopK       *bool           `json:"norm_topk_prob"`
	Streams        int             `json:"hc_count"`
	LowRank        int             `json:"hc_lowrank"`
	IndexHeads     int             `json:"indexer_n_heads"`
	IndexKVHeads   int             `json:"indexer_kv_heads"`
	IndexDim       int             `json:"indexer_head_dim"`
	Budget         int             `json:"indexer_budget"`
	Block          int             `json:"indexer_compress_ratio"`
	PLELayers      []int           `json:"ple_layer_ids"`
	PLEDim         int             `json:"ple_embed_dim"`
	PLEConv        int             `json:"ple_conv_kernel_size"`
	NGram          int             `json:"ngram_size"`
	NGramHeads     int             `json:"heads_per_ngram"`
	NGramShards    int             `json:"split_ngram_parts"`
	Eps            float64         `json:"rms_norm_eps"`
	Act            string          `json:"hidden_act"`
	OutputGate     string          `json:"output_gate_type"`
	AttentionBias  bool            `json:"attention_bias"`
	TiedEmbeddings bool            `json:"tie_word_embeddings"`
	EOS            json.RawMessage `json:"eos_token_id"`
	Quantization   any             `json:"quantization_config"`
	RopeScaling    any             `json:"rope_scaling"`
	Rope           struct {
		Type    string  `json:"rope_type"`
		Theta   float64 `json:"rope_theta"`
		Partial float64 `json:"partial_rotary_factor"`
		// How many of the frequencies turn by a token's time, its row and its column. They take turns.
		Section     [3]int `json:"mrope_section"`
		Interleaved bool   `json:"mrope_interleaved"`
	} `json:"rope_parameters"`

	Vision   *visionConfig `json:"-"`
	pad      int           // the token that stands for a picture's
	framePad int           // and for a video's

	eos       []int
	rotaryDim int
	plain     bool // one stream with a norm before each block, attention to every token, and no n-gram table
}

func readConfig(path string) (*config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var outer struct {
		Text         json.RawMessage `json:"text_config"`
		Vision       *visionConfig   `json:"vision_config"`
		Pad          *int            `json:"image_token_id"`
		Frames       *int            `json:"video_token_id"`
		Quantization any             `json:"quantization_config"`
	}
	if err := json.Unmarshal(data, &outer); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if outer.Text != nil {
		data = outer.Text
	}
	c := &config{}
	if err := json.Unmarshal(data, c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if c.Quantization == nil {
		c.Quantization = outer.Quantization
	}
	if err := c.check(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if outer.Vision != nil && !c.plain { // MiniCPM-o's eyes are of another kind, not read so far
		c.Vision, c.pad, c.framePad = outer.Vision, -1, -1
		if outer.Pad != nil {
			c.pad = *outer.Pad
		}
		if outer.Frames != nil {
			c.framePad = *outer.Frames
		}
		if err := c.Vision.check(c); err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
	}
	return c, nil
}

// axis gives which part of a token's spot the i-th frequency turns by.
func (c *config) axis(i int) int {
	if a := i % 3; i < 3*c.Rope.Section[a] {
		return a
	}
	return 0
}

// word gives the token that the n-gram table knows a token by.
func (c *config) word(id int) int {
	if id >= firstFrames {
		return c.framePad
	} else if id >= firstPicture {
		return c.pad
	}
	return id
}

// check refuses what this engine doesn't compute, by the rules of the reference's validate_architecture.
func (c *config) check() error {
	if c.ModelType == museType {
		return errors.New("Muse Glimmer only runs with `goin run`, on the CPU, so far")
	}
	if c.ModelType == omniType {
		c.ModelType = c.TextType
	}
	c.plain = c.ModelType == plainType
	if !c.plain && c.ModelType != "qwen4_moe_text" {
		return errors.New("unsupported: model_type " + c.ModelType)
	}
	sizes := map[string]int{
		"vocab_size": c.Vocab, "hidden_size": c.Hidden, "num_hidden_layers": c.Layers,
		"num_attention_heads": c.Heads, "num_key_value_heads": c.KVHeads, "head_dim": c.HeadDim,
		"linear_conv_kernel_dim": c.LinConv, "linear_key_head_dim": c.LinKeyDim,
		"linear_value_head_dim": c.LinValueDim, "linear_num_key_heads": c.LinKeyHeads,
		"linear_num_value_heads": c.LinValueHeads, "moe_intermediate_size": c.ExpertDim,
		"shared_expert_intermediate_size": c.SharedDim, "num_experts": c.Experts,
		"num_experts_per_tok": c.Active,
	}
	if c.plain {
		c.Streams, c.LowRank, c.PLELayers = 1, 0, nil
		c.IndexHeads, c.IndexKVHeads, c.IndexDim, c.NGram = 0, 0, 0, 0
		c.Block, c.Budget = 32, 1<<30 // for the cards, whose kernels take blocks of tokens: here all of them
	} else {
		for name, n := range map[string]int{"hc_count": c.Streams, "hc_lowrank": c.LowRank,
			"indexer_n_heads": c.IndexHeads, "indexer_kv_heads": c.IndexKVHeads, "indexer_head_dim": c.IndexDim,
			"indexer_budget": c.Budget, "indexer_compress_ratio": c.Block} {
			sizes[name] = n
		}
	}
	if len(c.PLELayers) > 0 {
		if c.PLEDim == 0 {
			c.PLEDim = c.Hidden
		}
		for name, n := range map[string]int{"ple_embed_dim": c.PLEDim, "ple_conv_kernel_size": c.PLEConv,
			"ngram_size": c.NGram, "heads_per_ngram": c.NGramHeads, "split_ngram_parts": c.NGramShards} {
			sizes[name] = n
		}
	}
	for name, n := range sizes {
		if n <= 0 || n > 1<<20 { // the limit keeps products of three from overflowing
			return fmt.Errorf("%s is missing or out of range: %d", name, n)
		}
	}
	var err error
	if c.eos, err = endTokens(c.EOS, c.Vocab); err != nil {
		return err
	}
	if c.OutputGate == "" {
		c.OutputGate = c.Act
	}
	rotary := float64(c.HeadDim) * c.Rope.Partial
	for i, kind := range c.LayerTypes {
		if kind == "full_attention" {
			c.LayerTypes[i] = "indexed_attention"
		} else if kind != "linear_attention" && kind != "indexed_attention" {
			return fmt.Errorf("unsupported layer type %q", kind)
		}
	}
	for _, rule := range []struct {
		ok   bool
		what string
	}{
		{c.Act == "silu", "hidden_act " + c.Act},
		{c.OutputGate == "sigmoid" || c.OutputGate == "silu", "output_gate_type " + c.OutputGate},
		{!c.AttentionBias, "attention_bias"},
		{!c.TiedEmbeddings, "tie_word_embeddings"},
		{c.Quantization == nil, "quantization_config"},
		{c.RopeScaling == nil, "rope_scaling"},
		{c.Rope.Type == "default", "rope_type " + strconv.Quote(c.Rope.Type)},
		{c.Rope.Theta > 0, "rope_theta missing or not positive"},
		{rotary >= 2 && c.Rope.Partial <= 1 && int(rotary)%2 == 0, "partial_rotary_factor missing, or an odd rotary size"},
		{c.plain || int(rotary) <= c.IndexDim, "a rotary size above indexer_head_dim"},
		{c.Eps > 0, "rms_norm_eps missing or not positive"},
		{len(c.LayerTypes) == c.Layers, "layer_types not one per layer"},
		{c.plain || c.Streams > 1, "hc_count below 2"},
		{c.Active <= c.Experts, "num_experts_per_tok above num_experts"},
		{c.plain || c.IndexKVHeads == 1, "indexer_kv_heads above 1"},
		{c.plain || c.Budget%c.Block == 0, "indexer_budget not a multiple of indexer_compress_ratio"},
		{c.Heads%c.KVHeads == 0, "num_attention_heads not a multiple of num_key_value_heads"},
		{c.LinValueHeads%c.LinKeyHeads == 0, "linear_num_value_heads not a multiple of linear_num_key_heads"},
		{len(c.PLELayers) <= 1, "more than one PLE layer"},
	} {
		if !rule.ok {
			return errors.New("unsupported: " + rule.what)
		}
	}
	c.rotaryDim = int(rotary)
	if len(c.PLELayers) == 1 {
		id := c.PLELayers[0]
		if id < 1 || id > c.Layers || c.LayerTypes[id-1] != "linear_attention" {
			return fmt.Errorf("ple_layer_ids: %d is not a linear-attention layer", id)
		}
		if c.NGram < 2 || c.PLEDim%((c.NGram-1)*c.NGramHeads) != 0 {
			return errors.New("ple_embed_dim is not a multiple of the number of n-gram heads")
		}
		if len(c.eos) == 0 {
			return errors.New("PLE needs an eos_token_id")
		}
	}
	return nil
}

// endTokens reads an eos_token_id: none, one, or a list.
func endTokens(raw json.RawMessage, vocab int) (ids []int, err error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	if json.Unmarshal(raw, &ids) != nil {
		ids = make([]int, 1)
		if err := json.Unmarshal(raw, &ids[0]); err != nil {
			return nil, fmt.Errorf("eos_token_id: %w", err)
		}
	}
	for _, id := range ids {
		if id < 0 || id >= vocab {
			return nil, fmt.Errorf("eos_token_id %d is outside the vocabulary", id)
		}
	}
	return ids, nil
}

// tensor is one stored tensor, its leading dimensions folded into rows.
type tensor struct {
	dtype      string
	rows, cols int
	data       []byte
	path       string
	offset     int
	used       bool
}

// mapFile maps a file for the life of the process.
func mapFile(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		return nil, fmt.Errorf("%s: empty or not a file", path)
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(info.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("%s: mmap: %w", path, err)
	}
	return data, nil
}

func rowBytes(dtype string, cols int) int {
	switch dtype {
	case "Q4":
		return q4RowBytes(cols)
	case "BF16":
		return 2 * cols
	case "F32":
		return 4 * cols
	case "I64":
		return 8 * cols
	}
	return 0
}

// readTensors adds the tensors of one safetensors file to all, under names without "language_model." or MiniCPM-o's "llm.".
func readTensors(path string, all map[string]*tensor) error {
	data, err := mapFile(path)
	if err != nil {
		return err
	}
	bad := func(what string) error { return fmt.Errorf("%s: damaged: %s", path, what) }
	if len(data) < 8 {
		return bad("no header")
	}
	n := binary.LittleEndian.Uint64(data)
	if n > uint64(len(data)-8) {
		return bad("the header runs past the end")
	}
	var header map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+n], &header); err != nil {
		return bad(err.Error())
	}
	start := 8 + int(n)
	body := data[start:]
	for name, raw := range header {
		if name == "__metadata__" {
			continue
		}
		var h struct {
			Dtype   string `json:"dtype"`
			Shape   []int  `json:"shape"`
			Offsets []int  `json:"data_offsets"`
		}
		if err := json.Unmarshal(raw, &h); err != nil {
			return bad(name + ": " + err.Error())
		}
		if len(h.Offsets) != 2 || h.Offsets[0] < 0 || h.Offsets[1] < h.Offsets[0] || h.Offsets[1] > len(body) {
			return bad(name + " lies outside the file")
		}
		t := &tensor{dtype: h.Dtype, rows: 1, cols: 1, path: path, offset: start + h.Offsets[0],
			data: body[h.Offsets[0]:h.Offsets[1]]}
		for i, d := range h.Shape {
			if d <= 0 || d > 1<<40/t.rows {
				return bad(name + " has a bad shape")
			}
			if i < len(h.Shape)-1 {
				t.rows *= d
			} else {
				t.cols = d
			}
		}
		if size := rowBytes(t.dtype, t.cols); size > 0 && (len(t.data)%size != 0 || len(t.data)/size != t.rows) {
			return bad(name + " has the wrong number of bytes for its shape")
		}
		name = strings.TrimPrefix(strings.Replace(name, "language_model.", "", 1), "llm.")
		if all[name] != nil {
			return bad(name + " is there twice")
		}
		all[name] = t
	}
	return nil
}

// loader hands out the model's tensors by name, checked against the shape the config calls for. It keeps
// the first error, and a list of what was asked for, which is what pack writes.
type loader struct {
	c       *config
	dir     string
	packed  bool
	tensors map[string]*tensor
	plan    []planned
	err     error
}

type planned struct {
	name  string
	parts []mat
	ints  []byte
	q4    bool
}

func open(dir string) (*loader, error) {
	c, err := readConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	l.c = c
	return l, nil
}

// openFiles is open without the config.
func openFiles(dir string) (*loader, error) {
	paths, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil {
		return nil, err
	}
	if len(paths) == 0 {
		return nil, fmt.Errorf("%s: no *.safetensors files", dir)
	}
	l := &loader{dir: dir, tensors: map[string]*tensor{}}
	for _, path := range paths {
		if err := readTensors(path, l.tensors); err != nil {
			return nil, err
		}
	}
	for _, t := range l.tensors {
		l.packed = l.packed || t.dtype == "Q4"
	}
	return l, nil
}

func (l *loader) fail(format string, args ...any) {
	if l.err == nil {
		l.err = fmt.Errorf(format, args...)
	}
}

func (l *loader) find(name string, rows, cols int) *tensor {
	if l.err != nil {
		return nil
	}
	t := l.tensors[name]
	if t == nil {
		l.fail("%s: no tensor %s", l.dir, name)
		return nil
	}
	if t.rows != rows || t.cols != cols {
		l.fail("%s: %s is %dx%d, the config calls for %dx%d", t.path, name, t.rows, t.cols, rows, cols)
		return nil
	}
	t.used = true
	return t
}

// view gives a matrix without planning to pack it.
func (l *loader) view(name string, rows, cols int) mat {
	if l.tensors[name+"_packed"] != nil {
		return l.viewF4(name, rows, cols)
	}
	t := l.find(name, rows, cols)
	if t == nil {
		return mat{}
	}
	m, err := asMat(t.dtype, rows, cols, t.data)
	if err != nil {
		l.fail("%s: %s: %w", t.path, name, err)
	}
	return m
}

// viewF4 is view for a matrix in Meta's int4 form: codes, and in tensors beside them an f16 scale and offset for each f4Group.
func (l *loader) viewF4(name string, rows, cols int) mat {
	if cols%f4Group != 0 {
		l.fail("%s: %s: %d columns are not a multiple of %d", l.dir, name, cols, f4Group)
	}
	part := func(suffix, dtype string, width, size int) []byte {
		t := l.find(name+suffix, rows, width)
		if t == nil {
			return nil
		}
		if t.dtype != dtype || len(t.data) != rows*width*size {
			l.fail("%s: %s%s is %d bytes of %s, not %d of %s", t.path, name, suffix, len(t.data), t.dtype, rows*width*size, dtype)
		}
		return t.data
	}
	return mat{rows: rows, cols: cols, f4: part("_packed", "U8", cols/2, 1),
		scales: part("_scale", "F16", cols/f4Group, 2), offsets: part("_offset", "F16", cols/f4Group, 2)}
}

func asMat(dtype string, rows, cols int, data []byte) (mat, error) {
	m := mat{rows: rows, cols: cols}
	switch dtype {
	case "Q4":
		m.q4 = data
	case "BF16":
		m.bf = data
	case "F32":
		if uintptr(unsafe.Pointer(&data[0]))%4 == 0 {
			m.f = unsafe.Slice((*float32)(unsafe.Pointer(&data[0])), rows*cols)
		} else {
			m.f = make([]float32, rows*cols)
			for i := range m.f {
				m.f[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
			}
		}
	default:
		return m, fmt.Errorf("unsupported dtype %q", dtype)
	}
	return m, nil
}

func (l *loader) keep(name string, q4 bool, parts ...mat) {
	l.plan = append(l.plan, planned{name: name, parts: parts, q4: q4})
}

// weight is a matrix that pack turns into Q4; plain, one that it writes as BF16.
func (l *loader) weight(name string, rows, cols int) mat {
	m := l.view(name, rows, cols)
	l.keep(name, true, m)
	return m
}

func (l *loader) plain(name string, rows, cols int) mat {
	m := l.view(name, rows, cols)
	l.keep(name, false, m)
	return m
}

// vector gives a small tensor's values plus add.
func (l *loader) vector(name string, n int, add float32) []float32 {
	m := l.plain(name, 1, n)
	if l.err != nil {
		return nil
	}
	x := make([]float32, n)
	m.row(0, x)
	for i := range x {
		x[i] += add
	}
	return x
}

func (l *loader) ints(name string, n int) []int64 {
	t := l.find(name, 1, n)
	if t == nil {
		return nil
	}
	if t.dtype != "I64" {
		l.fail("%s: %s is %s, not I64", t.path, name, t.dtype)
		return nil
	}
	l.plan = append(l.plan, planned{name: name, ints: t.data})
	x := make([]int64, n)
	for i := range x {
		x[i] = int64(binary.LittleEndian.Uint64(t.data[8*i:]))
	}
	return x
}

// experts gives every expert's gate, up and down matrices, stored fused or one by one.
func (l *loader) experts(prefix string) (gate, up, down []mat) {
	n, h, d := l.c.Experts, l.c.Hidden, l.c.ExpertDim
	if l.tensors[prefix+"gate_up_proj"] != nil {
		both, all := l.weight(prefix+"gate_up_proj", n*2*d, h), l.weight(prefix+"down_proj", n*h, d)
		for e := 0; e < n && l.err == nil; e++ {
			gate = append(gate, both.part(2*e*d, d))
			up = append(up, both.part((2*e+1)*d, d))
			down = append(down, all.part(e*h, h))
		}
		return
	}
	var both []mat
	for e := 0; e < n && l.err == nil; e++ {
		at := prefix + strconv.Itoa(e)
		gate = append(gate, l.view(at+".gate_proj.weight", d, h))
		up = append(up, l.view(at+".up_proj.weight", d, h))
		down = append(down, l.view(at+".down_proj.weight", h, d))
		both = append(both, gate[e], up[e])
	}
	l.keep(prefix+"gate_up_proj", true, both...)
	l.keep(prefix+"down_proj", true, down...)
	return
}

// shard is a piece of the n-gram table, left in the file it was released in.
type shard struct {
	mat
	path   string
	offset int
}

// ngramTable finds the table's pieces: through ngram.txt if there is one, or else by their names.
func (l *loader) ngramTable(prefix string, cols int) (table []shard) {
	if l.err != nil {
		return nil
	}
	list := filepath.Join(l.dir, "ngram.txt")
	text, err := os.ReadFile(list)
	if errors.Is(err, fs.ErrNotExist) {
		for i := range l.c.NGramShards {
			name := fmt.Sprintf("%sshard_%d.weight", prefix, i)
			t := l.tensors[name]
			if t == nil {
				l.fail("%s: no tensor %s", l.dir, name)
				return nil
			}
			m := l.view(name, t.rows, cols)
			table = append(table, shard{m, t.path, t.offset})
		}
	} else if err != nil {
		l.fail("%w", err)
	} else {
		files := map[string][]byte{}
		for i, line := range strings.Split(strings.TrimRight(string(text), "\n"), "\n") {
			f := strings.Split(line, "\t")
			var n [3]int
			ok := len(f) == 4
			for j := 0; ok && j < 3; j++ {
				n[j], err = strconv.Atoi(f[j+1])
				ok = err == nil && n[j] >= 0
			}
			offset, rows, size := n[0], n[1], n[2]
			if !ok || rows == 0 || size != 2 && size != 4 {
				l.fail("%s: line %d is damaged", list, i+1)
				return nil
			}
			path := f[0]
			if !filepath.IsAbs(path) {
				path = filepath.Join(l.dir, path)
			}
			if files[path] == nil {
				if files[path], err = mapFile(path); err != nil {
					l.fail("%s: line %d: %w", list, i+1, err)
					return nil
				}
			}
			data := files[path]
			if offset > len(data) || rows > (len(data)-offset)/(cols*size) {
				l.fail("%s: line %d runs past the end of %s", list, i+1, path)
				return nil
			}
			m, err := asMat(map[int]string{2: "BF16", 4: "F32"}[size], rows, cols, data[offset:][:rows*cols*size])
			if err != nil {
				l.fail("%s: %w", list, err)
			}
			table = append(table, shard{m, path, offset})
		}
		if len(table) != l.c.NGramShards {
			l.fail("%s: %d pieces, the config calls for %d", list, len(table), l.c.NGramShards)
		}
	}
	return table
}

// unused reports a tensor that nothing asked for: a part this engine would leave out.
func (l *loader) unused() {
	for name, t := range l.tensors {
		if !t.used && (strings.HasPrefix(name, "model.layers.") || strings.HasPrefix(name, "lm_head.") ||
			strings.HasPrefix(name, "model.visual.") && l.c.Vision != nil) {
			l.fail("%s: unsupported tensor %s", t.path, name)
		}
	}
}
