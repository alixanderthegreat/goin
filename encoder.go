package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"

	"github.com/alixanderthegreat/goin/cuda"
)

// encoderRows is how many tokens go through the card at once, and so the most in a text.
const encoderRows = 2048

// encoderShape is what the two small text models, EmbeddingGemma 2 and Qwen3, are made of.
type encoderShape struct {
	hidden, inner, heads, vocab int
	eps                         float32
	shapes                      []encoderLayerShape
	gemma                       bool // it has norms after each part too, gates every layer by the token itself, and reads both ways
	limit                       int  // the most tokens in a text
	out                         int  // values that EmbeddingGemma 2 projects to
}

type encoderLayerShape struct {
	head, kv int // values in a head, and heads that keys and values have
	theta    float64
}

func (s *encoderShape) check() error {
	size := func(n, most int) bool { return n > 0 && n <= most }
	ok := size(s.hidden, 1<<13) && size(s.inner, 1<<15) && size(s.heads, 1<<6) && size(s.vocab, 1<<20) && size(len(s.shapes), 1<<8) && s.eps > 0 && size(s.limit, encoderRows)
	for _, l := range s.shapes {
		ok = ok && slices.Contains([]int{128, 256, 512}, l.head) && size(l.kv, s.heads) && s.heads%l.kv == 0 && l.theta > 0
	}
	if !ok {
		return errors.New("unsupported: a shape that the encoder isn't made for")
	}
	return nil
}

// readGemma reads the text model in EmbeddingGemma 2's config.json.
func readGemma(data []byte) (*encoderShape, error) {
	type rope struct {
		Theta float64 `json:"rope_theta"`
		Type  string  `json:"rope_type"`
	}
	type layer struct {
		Head int `json:"head_dim"`
		KV   int `json:"num_key_value_heads"`
	}
	var all struct {
		Text struct {
			layer
			ModelType string           `json:"model_type"`
			Act       string           `json:"hidden_activation"`
			Bias      bool             `json:"attention_bias"`
			Hidden    int              `json:"hidden_size"`
			Gate      int              `json:"hidden_size_per_layer_input"`
			Inner     int              `json:"intermediate_size"`
			Heads     int              `json:"num_attention_heads"`
			Layers    int              `json:"num_hidden_layers"`
			Vocab     int              `json:"vocab_size"`
			Out       int              `json:"embedding_dim"`
			Eps       float32          `json:"rms_norm_eps"`
			Window    int              `json:"sliding_window"`
			Kinds     []string         `json:"layer_types"`
			Each      map[string]layer `json:"per_layer_config"`
			Rope      map[string]rope  `json:"rope_parameters"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(data, &all); err != nil {
		return nil, err
	}
	c := &all.Text
	if c.ModelType != "embedding_gemma2_text" || c.Act != "gelu_pytorch_tanh" || c.Bias || c.Gate != c.Hidden || c.Layers != len(c.Kinds) || c.Out < 1 || c.Out > 1<<13 || c.Window < 1 {
		return nil, errors.New("unsupported: it isn't an EmbeddingGemma 2 as released")
	}
	// In a text no longer than this every token is in the window of every other, so there is none to keep to.
	s := &encoderShape{hidden: c.Hidden, inner: c.Inner, heads: c.Heads, vocab: c.Vocab, eps: c.Eps, gemma: true, limit: min(c.Window+1, encoderRows), out: c.Out}
	for i, kind := range c.Kinds {
		r, ok := c.Rope[kind]
		if !ok || r.Type != "default" {
			return nil, fmt.Errorf("unsupported: rope_parameters of %q", kind)
		}
		l := encoderLayerShape{c.Head, c.KV, r.Theta}
		if x, ok := c.Each[fmt.Sprintf("%02d", i)]; ok {
			if x.Head > 0 {
				l.head = x.Head
			}
			if x.KV > 0 {
				l.kv = x.KV
			}
		}
		s.shapes = append(s.shapes, l)
	}
	return s, s.check()
}

// readQwen3 reads Qwen3's config.json.
func readQwen3(data []byte) (*encoderShape, error) {
	var c struct {
		ModelType string          `json:"model_type"`
		Act       string          `json:"hidden_act"`
		Bias      bool            `json:"attention_bias"`
		Hidden    int             `json:"hidden_size"`
		Inner     int             `json:"intermediate_size"`
		Heads     int             `json:"num_attention_heads"`
		KV        int             `json:"num_key_value_heads"`
		Head      int             `json:"head_dim"`
		Layers    int             `json:"num_hidden_layers"`
		Vocab     int             `json:"vocab_size"`
		Eps       float32         `json:"rms_norm_eps"`
		Theta     float64         `json:"rope_theta"`
		Scaling   json.RawMessage `json:"rope_scaling"`
		Sliding   bool            `json:"use_sliding_window"`
		Tied      bool            `json:"tie_word_embeddings"`
	}
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, err
	}
	if c.ModelType != "qwen3" || c.Act != "silu" || c.Bias || c.Sliding || !c.Tied || len(c.Scaling) > 0 && string(c.Scaling) != "null" || c.Layers < 1 || c.Layers > 1<<8 {
		return nil, errors.New("unsupported: it isn't a small Qwen3 as released")
	}
	s := &encoderShape{hidden: c.Hidden, inner: c.Inner, heads: c.Heads, vocab: c.Vocab, eps: c.Eps, limit: encoderRows,
		shapes: slices.Repeat([]encoderLayerShape{{c.Head, c.KV, c.Theta}}, c.Layers)}
	return s, s.check()
}

// encoder is a small text model on a card. It reads whole texts, many at once, and keeps nothing of them. Its methods must
// be called one at a time.
//
// The weights are f16, as are the inputs of the products. Everything else is f32.
type encoder struct {
	*encoderShape
	g       *gpu
	words   *tensor // on the host
	project []float32
	layers  []encoderLayer
	norm    cuda.Buf
	pleNorm cuda.Buf
	turns   map[encoderLayerShape]*encoderTurn // by head and theta

	first, x, normed, seen, q, k, v, up, gate, segs cuda.Buf
}

type encoderLayer struct {
	encoderLayerShape
	turn                           *encoderTurn
	before, after, before2, after2 cuda.Buf // norms
	normQ, normK                   cuda.Buf
	q, k, v, o, up, gate, down     towerMat
	pleIn, pleGate, pleOut         towerMat
	plePost                        cuda.Buf
	scale                          float32
}

// encoderTurn is the rotation by position, on the host for every position and on the card for the rows under way.
type encoderTurn struct {
	half             int
	cos, sin         []float32
	rowsCos, rowsSin []float32
	onCos, onSin     cuda.Buf
}

func newEncoderTurn(l encoderLayerShape, limit int) *encoderTurn {
	t := &encoderTurn{half: l.head / 2}
	t.cos, t.sin = make([]float32, limit*t.half), make([]float32, limit*t.half)
	for at := range limit {
		for i := range t.half {
			s, c := math.Sincos(float64(float32(at) * float32(math.Pow(l.theta, -float64(2*i)/float64(l.head)))))
			t.sin[at*t.half+i], t.cos[at*t.half+i] = float32(s), float32(c)
		}
	}
	return t
}

// loadEncoder puts a released checkpoint on a card. read is what makes out its config.json.
func loadEncoder(dir string, card int, read func([]byte) (*encoderShape, error)) (*encoder, error) {
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	shape, err := read(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	l, err := openTensors(dir)
	if err != nil {
		return nil, err
	}
	d, err := cuda.Open(card)
	if err != nil {
		return nil, err
	}
	e := &encoder{encoderShape: shape, g: &gpu{d: d}, turns: map[encoderLayerShape]*encoderTurn{}}
	err = d.Do(func() (err error) {
		if e.g.k, err = d.Encoder(); err != nil {
			return err
		}
		if e.g.s, err = d.NewStream(); err != nil {
			return err
		}
		e.upload(l)
		return errors.Join(l.err, e.g.err)
	})
	if err != nil {
		return nil, errors.Join(err, d.Close())
	}
	return e, nil
}

func (e *encoder) close() error { return e.g.d.Close() }

func (e *encoder) upload(l *loader) {
	g, n := e.g, e.hidden
	values := func(name string, rows, cols int) []float32 {
		if t := l.find(name, rows, cols); t != nil {
			return t.floats()
		}
		return nil
	}
	norm := func(name string, n int) cuda.Buf {
		if x := values(name+".weight", 1, n); x != nil {
			return g.floats(x)
		}
		return 0
	}
	matrix := func(name string, out, in int) towerMat {
		m := towerMat{out: out, in: in}
		if t := l.find(name+".weight", out, in); t != nil {
			m.w = g.half(l, t)
		}
		return m
	}
	root := "model."
	if e.gemma {
		root = "" // and what readTensors takes off
		e.project = values("embedding_projection.weight", e.out, n)
		e.pleNorm = norm("ple.per_layer_projection_norm", n)
	}
	e.words = l.find(root+"embed_tokens.weight", e.vocab, n)
	e.norm = norm(root+"norm", n)
	var gates *tensor
	if e.gemma {
		gates = l.find("ple.per_layer_model_projection.weight", len(e.shapes)*n, n)
	}
	most, keys := 0, 0
	for i, shape := range e.shapes {
		if l.err != nil || g.err != nil {
			return
		}
		at := root + "layers." + strconv.Itoa(i) + "."
		y := encoderLayer{encoderLayerShape: shape, scale: 1}
		most, keys = max(most, e.heads*shape.head), max(keys, shape.kv*shape.head)
		key := encoderLayerShape{head: shape.head, theta: shape.theta}
		if y.turn = e.turns[key]; y.turn == nil {
			y.turn = newEncoderTurn(shape, e.limit)
			y.turn.onCos, y.turn.onSin = g.alloc(encoderRows*shape.head/2), g.alloc(encoderRows*shape.head/2)
			e.turns[key] = y.turn
		}
		y.q, y.k = matrix(at+"self_attn.q_proj", e.heads*shape.head, n), matrix(at+"self_attn.k_proj", shape.kv*shape.head, n)
		y.v, y.o = matrix(at+"self_attn.v_proj", shape.kv*shape.head, n), matrix(at+"self_attn.o_proj", n, e.heads*shape.head)
		y.normQ, y.normK = norm(at+"self_attn.q_norm", shape.head), norm(at+"self_attn.k_norm", shape.head)
		y.gate, y.up, y.down = matrix(at+"mlp.gate_proj", e.inner, n), matrix(at+"mlp.up_proj", e.inner, n), matrix(at+"mlp.down_proj", n, e.inner)
		y.before = norm(at+"input_layernorm", n)
		if e.gemma {
			y.after, y.before2, y.after2 = norm(at+"post_attention_layernorm", n), norm(at+"pre_feedforward_layernorm", n), norm(at+"post_feedforward_layernorm", n)
			y.pleGate, y.pleOut = matrix(at+"ple_block.per_layer_input_gate", n, n), matrix(at+"ple_block.per_layer_projection", n, n)
			y.plePost = norm(at+"ple_block.post_per_layer_input_norm", n)
			if x := values(at+"layer_scalar", 1, 1); x != nil {
				y.scale = x[0]
			}
			if gates != nil {
				part := *gates
				size := len(gates.data) / gates.rows * n
				part.rows, part.data = n, gates.data[i*size:][:size]
				y.pleIn = towerMat{out: n, in: n, w: g.half(l, &part)}
			}
		} else {
			y.before2 = norm(at+"post_attention_layernorm", n)
		}
		e.layers = append(e.layers, y)
	}
	const rows = encoderRows
	e.first, e.x, e.normed = g.alloc(rows*n), g.alloc(rows*n), g.alloc(rows*n)
	e.q, e.k, e.v, e.seen = g.alloc(rows*most), g.alloc(rows*keys), g.alloc(rows*keys), g.alloc(rows*most)
	e.up, e.gate, e.segs = g.alloc(rows*max(e.inner, n)), g.alloc(rows*max(e.inner, n)), g.alloc(rows+1)
}

// run reads texts, and gives each one's last vectors, [tokens][hidden], to f. They are only good until it returns.
func (e *encoder) run(ctx context.Context, texts [][]int, f func(i int, rows []float32) error) error {
	for _, ids := range texts {
		if len(ids) == 0 || len(ids) > e.limit {
			return fmt.Errorf("a text of %d tokens, with room for %d", len(ids), e.limit)
		}
		for _, id := range ids {
			if id < 0 || id >= e.vocab {
				return fmt.Errorf("token id %d is outside the vocabulary of %d", id, e.vocab)
			}
		}
	}
	for from := 0; from < len(texts); {
		if err := ctx.Err(); err != nil {
			return err
		}
		segs := []int32{0}
		to := from
		for ; to < len(texts) && int(segs[len(segs)-1])+len(texts[to]) <= encoderRows; to++ {
			segs = append(segs, segs[len(segs)-1]+int32(len(texts[to])))
		}
		out, err := e.read(texts[from:to], segs)
		if err != nil {
			return err
		}
		for i := range to - from {
			if err := f(from+i, out[int(segs[i])*e.hidden:int(segs[i+1])*e.hidden]); err != nil {
				return err
			}
		}
		from = to
	}
	return nil
}

func (e *encoder) read(texts [][]int, segs []int32) ([]float32, error) {
	n, rows, longest := e.hidden, int(segs[len(segs)-1]), 0
	x := make([]float32, rows*n)
	for _, t := range e.turns {
		t.rowsCos, t.rowsSin = make([]float32, 0, rows*t.half), make([]float32, 0, rows*t.half)
	}
	for i, ids := range texts {
		longest = max(longest, len(ids))
		for j, id := range ids {
			e.words.row(id, x[(int(segs[i])+j)*n:][:n])
		}
		for _, t := range e.turns {
			t.rowsCos, t.rowsSin = append(t.rowsCos, t.cos[:len(ids)*t.half]...), append(t.rowsSin, t.sin[:len(ids)*t.half]...)
		}
	}
	if e.gemma {
		by := float32(math.Sqrt(float64(n)))
		for i := range x {
			x[i] *= by
		}
	}
	err := e.g.d.Do(func() error {
		s := e.g.s
		s.Upload(e.x, x)
		if e.gemma {
			s.Upload(e.first, x)
		}
		if err := cuda.Upload(e.segs, segs); err != nil {
			return err
		}
		for _, t := range e.turns {
			s.Upload(t.onCos, t.rowsCos)
			s.Upload(t.onSin, t.rowsSin)
		}
		for i := range e.layers {
			e.layer(&e.layers[i], rows, longest, len(texts))
		}
		e.normalize(e.x, e.norm, e.normed, rows, n, e.eps, false, 1)
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(x, e.normed)
	})
	return x, err
}

func (e *encoder) layer(l *encoderLayer, rows, longest, texts int) {
	g, s, n := e.g, e.g.s, e.hidden
	wide, narrow := e.heads*l.head, l.kv*l.head
	e.normalize(e.x, l.before, e.normed, rows, n, e.eps, false, 1)
	g.gemm(&l.q, e.normed, e.q, rows, false)
	g.gemm(&l.k, e.normed, e.k, rows, false)
	g.gemm(&l.v, e.normed, e.v, rows, false)
	e.normalize(e.q, l.normQ, e.q, rows*e.heads, l.head, e.eps, false, 1)
	e.normalize(e.k, l.normK, e.k, rows*l.kv, l.head, e.eps, false, 1)
	scale, causal, tile := 1/math.Sqrt(float64(l.head)), 1, 64
	if e.gemma {
		e.normalize(e.v, 0, e.v, rows*l.kv, l.head, e.eps, false, 1)
		scale, causal = 1, 0
	}
	if l.head == 512 {
		tile = 32
	}
	s.Launch(g.k["vision_rope"], cuda.Over(rows*wide/2, 256), e.q, l.turn.onCos, l.turn.onSin, e.heads, l.head/2, rows*wide/2)
	s.Launch(g.k["vision_rope"], cuda.Over(rows*narrow/2, 256), e.k, l.turn.onCos, l.turn.onSin, l.kv, l.head/2, rows*narrow/2)
	s.Launch(g.k["encoder_attn_hd"+strconv.Itoa(l.head)], cuda.Grid{X: (longest + tile - 1) / tile, Y: e.heads, Z: texts, Block: 256},
		e.q, e.k, e.v, e.seen, e.segs, e.heads, l.kv, float32(scale*math.Log2E), causal)
	e.add(&l.o, e.seen, l.after, rows, 1)

	e.normalize(e.x, l.before2, e.normed, rows, n, e.eps, false, 1)
	g.gemm(&l.gate, e.normed, e.gate, rows, false)
	g.gemm(&l.up, e.normed, e.up, rows, false)
	e.activate(rows * e.inner)
	e.add(&l.down, e.gate, l.after2, rows, 1)

	if e.gemma {
		// What the token itself says to this layer. The reference scales it by 1/sqrt(n) first, which only the norm's eps shows.
		g.gemm(&l.pleIn, e.first, e.seen, rows, false)
		e.normalize(e.seen, e.pleNorm, e.up, rows, n, e.eps*float32(n), false, 1)
		g.gemm(&l.pleGate, e.x, e.gate, rows, false)
		e.activate(rows * n)
		e.add(&l.pleOut, e.gate, l.plePost, rows, l.scale)
	}
}

// add adds m times every row of from to x, by way of a norm if there is one.
func (e *encoder) add(m *towerMat, from, norm cuda.Buf, rows int, scale float32) {
	if norm == 0 {
		e.g.gemm(m, from, e.x, rows, true)
		return
	}
	e.g.gemm(m, from, e.normed, rows, false)
	e.normalize(e.normed, norm, e.x, rows, e.hidden, e.eps, true, scale)
}

func (e *encoder) activate(n int) {
	silu := 1
	if e.gemma {
		silu = 0
	}
	e.g.s.Launch(e.g.k["encoder_gate"], cuda.Over(n, 256), e.gate, e.up, n, silu)
}

func (e *encoder) normalize(x, w, y cuda.Buf, rows, n int, eps float32, add bool, scale float32) {
	more := 0
	if add {
		more = 1
	}
	e.g.s.Launch(e.g.k["encoder_norm"], cuda.Grid{X: rows, Block: 128}, x, w, y, n, eps, more, scale)
}
