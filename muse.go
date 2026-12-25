package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// muse is Muse Glimmer: equal layers of attention and one SwiGLU, each with a norm before and after. Most layers look back
// a window of tokens and turn keys and queries by position; the others look at everything, and know no positions.
type muse struct {
	c        *museConfig
	embed    mat
	layers   []museLayer
	norm     []float32
	head     mat
	freq     []float32
	cos, sin []float32
	ones     []float32
	now      int  // the next token's position
	rounds   bool // products take inputs rounded to int8, and queries, weights and the cache are f16, as on the cards

	x, out     []float32
	in         *vec
	q, gate    []float32
	attn       *vec
	open, wide []float32 // the SwiGLU's gate, and its values
	inner      *vec
	weights    []float32
	logits     []float32

	taps   []int     // the layers a drafter reads
	tapped []float32 // what they made of the last token
}

type museLayer struct {
	window                 int // 0 is everything
	turns                  bool
	q, k, v, o, gate       mat
	open, up, down         mat
	before, after          []float32 // norms around the attention
	beforeInner, afterDown []float32 // and around the SwiGLU
	keys, values           rows
}

type museConfig struct {
	ModelType  string          `json:"model_type"`
	Vocab      int             `json:"vocab_size"`
	Hidden     int             `json:"hidden_size"`
	Inner      int             `json:"intermediate_size"`
	Layers     int             `json:"num_hidden_layers"`
	LayerTypes []string        `json:"layer_types"`
	LayerTheta []float64       `json:"layer_rope_theta"`
	Heads      int             `json:"num_attention_heads"`
	KVHeads    int             `json:"num_key_value_heads"`
	HeadDim    int             `json:"head_dim"`
	Window     int             `json:"sliding_window"`
	Eps        float64         `json:"rms_norm_eps"`
	PostEps    float64         `json:"post_norm_eps"`
	QueryScale float64         `json:"qk_scale_factor"`
	OutScale   float64         `json:"output_multiplier"`
	SoftCap    float64         `json:"final_logit_softcapping"`
	Act        string          `json:"hidden_activation"`
	Bias       bool            `json:"attention_bias"`
	Tied       bool            `json:"tie_word_embeddings"`
	EOS        json.RawMessage `json:"eos_token_id"`
	Rope       struct {
		Type  string  `json:"rope_type"`
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`

	eos []int
}

const museType = "muse_glimmer_text"

// textConfig gives the part of a config.json that is about the text model, its type, and how the weights are stored.
func textConfig(path string) (text []byte, kind, stored string, err error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, "", "", err
	}
	var outer struct {
		Text   json.RawMessage `json:"text_config"`
		Stored struct {
			Method string `json:"quant_method"`
		} `json:"quantization_config"`
	}
	var inner struct {
		Type string `json:"model_type"`
	}
	if err := json.Unmarshal(data, &outer); err != nil {
		return nil, "", "", fmt.Errorf("%s: %w", path, err)
	}
	if outer.Text != nil {
		data = outer.Text
	}
	if err := json.Unmarshal(data, &inner); err != nil {
		return nil, "", "", fmt.Errorf("%s: %w", path, err)
	}
	return data, inner.Type, outer.Stored.Method, nil
}

func readMuseConfig(path string) (*museConfig, error) {
	text, _, stored, err := textConfig(path)
	if err != nil {
		return nil, err
	}
	c := &museConfig{}
	if err = json.Unmarshal(text, c); err == nil {
		err = c.check(stored)
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return c, nil
}

// check refuses what this engine doesn't compute.
func (c *museConfig) check(stored string) error {
	for name, n := range map[string]int{
		"vocab_size": c.Vocab, "hidden_size": c.Hidden, "intermediate_size": c.Inner, "num_hidden_layers": c.Layers,
		"num_attention_heads": c.Heads, "num_key_value_heads": c.KVHeads, "head_dim": c.HeadDim, "sliding_window": c.Window,
	} {
		if n <= 0 || n > 1<<20 {
			return fmt.Errorf("%s is missing or out of range: %d", name, n)
		}
	}
	if len(c.LayerTheta) == 0 { // the reference turns every layer then
		for range c.Layers {
			c.LayerTheta = append(c.LayerTheta, c.Rope.Theta)
		}
	}
	for _, rule := range []struct {
		ok   bool
		what string
	}{
		{c.ModelType == museType, "model_type " + c.ModelType},
		{c.Act == "silu", "hidden_activation " + c.Act},
		{!c.Bias, "attention_bias"},
		{!c.Tied, "tie_word_embeddings"},
		{stored == "" || stored == "fractional_q4", "quant_method " + stored},
		{c.Rope.Type == "default", "rope_type " + strconv.Quote(c.Rope.Type)},
		{c.Rope.Theta > 0, "rope_theta missing or not positive"},
		{c.Eps > 0 && c.PostEps > 0, "a norm's epsilon missing or not positive"},
		{c.QueryScale > 0 && c.OutScale > 0 && c.SoftCap > 0, "qk_scale_factor, output_multiplier or final_logit_softcapping missing"},
		{len(c.LayerTypes) == c.Layers && len(c.LayerTheta) == c.Layers, "layer_types or layer_rope_theta not one per layer"},
		{c.Heads%c.KVHeads == 0, "num_attention_heads not a multiple of num_key_value_heads"},
		{c.HeadDim%2 == 0, "an odd head_dim"},
	} {
		if !rule.ok {
			return errors.New("unsupported: " + rule.what)
		}
	}
	for i, kind := range c.LayerTypes {
		if kind != "sliding_attention" && kind != "full_attention" {
			return fmt.Errorf("unsupported layer type %q", kind)
		}
		if theta := c.LayerTheta[i]; theta != 0 && theta != c.Rope.Theta {
			return errors.New("unsupported: layers with different rope_theta")
		}
	}
	var err error
	c.eos, err = endTokens(c.EOS, c.Vocab)
	return err
}

func loadMuse(dir string) (*muse, error) {
	c, err := readMuseConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	n, heads, shared := c.Hidden, c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	m := &muse{c: c,
		embed: l.weight("model.embed_tokens.weight", c.Vocab, n),
		head:  l.weight("lm_head.weight", c.Vocab, n),
		norm:  l.vector("model.norm.weight", n, 0),
	}
	for i := 0; i < c.Layers && l.err == nil; i++ {
		at := "model.layers." + strconv.Itoa(i) + "."
		y := museLayer{
			turns:       c.LayerTheta[i] != 0,
			q:           l.weight(at+"self_attn.q_proj.weight", heads, n),
			k:           l.weight(at+"self_attn.k_proj.weight", shared, n),
			v:           l.weight(at+"self_attn.v_proj.weight", shared, n),
			o:           l.weight(at+"self_attn.o_proj.weight", n, heads),
			gate:        l.weight(at+"self_attn.gate_proj.weight", heads, n),
			open:        l.weight(at+"mlp.gate_proj.weight", c.Inner, n),
			up:          l.weight(at+"mlp.up_proj.weight", c.Inner, n),
			down:        l.weight(at+"mlp.down_proj.weight", n, c.Inner),
			before:      l.vector(at+"input_layernorm.weight", n, 1),
			after:       l.vector(at+"post_attention_layernorm.weight", n, 1),
			beforeInner: l.vector(at+"pre_feedforward_layernorm.weight", n, 1),
			afterDown:   l.vector(at+"post_feedforward_layernorm.weight", n, 1),
			keys:        rows{width: shared},
			values:      rows{width: shared},
		}
		if c.LayerTypes[i] == "sliding_attention" {
			y.window = c.Window
		}
		m.layers = append(m.layers, y)
	}
	for name, t := range l.tensors {
		if !t.used && (strings.HasPrefix(name, "model.layers.") || strings.HasPrefix(name, "lm_head.")) {
			l.fail("%s: unsupported tensor %s", t.path, name)
		}
	}
	if l.err != nil {
		return nil, l.err
	}

	half := c.HeadDim / 2
	m.freq, m.cos, m.sin = make([]float32, half), make([]float32, half), make([]float32, half)
	for i := range m.freq {
		m.freq[i] = float32(math.Pow(c.Rope.Theta, -float64(2*i)/float64(c.HeadDim)))
	}
	m.ones = make([]float32, max(n, c.HeadDim))
	for i := range m.ones {
		m.ones[i] = 1
	}
	m.x, m.out, m.in = make([]float32, n), make([]float32, n), newVec(n)
	m.q, m.gate, m.attn = make([]float32, heads), make([]float32, heads), newVec(heads)
	m.open, m.wide, m.inner = make([]float32, c.Inner), make([]float32, c.Inner), newVec(c.Inner)
	m.logits = make([]float32, c.Vocab)
	return m, nil
}

// step feeds one token. It gives the next token's logits if asked to, in a slice the next step reuses.
func (m *muse) step(id int, want bool) ([]float32, error) {
	c := m.c
	if id < 0 || id >= c.Vocab {
		return nil, fmt.Errorf("token %d is outside the vocabulary of %d", id, c.Vocab)
	}
	for i, f := range m.freq {
		s, co := math.Sincos(float64(float32(m.now) * f)) // the reference's angle is an f32 product
		m.sin[i], m.cos[i] = float32(s), float32(co)
	}
	m.now++
	m.tapped = m.tapped[:0]
	m.embed.row(id, m.x)
	rmsNorm(m.x, m.x, m.ones[:c.Hidden], c.Eps)
	for i := range m.layers {
		y := &m.layers[i]
		rmsNorm(m.in.f, m.x, y.before, c.Eps)
		m.attend(y)
		rmsNorm(m.out, m.out, y.after, c.PostEps)
		axpy(m.x, m.out, 1)

		rmsNorm(m.in.f, m.x, y.beforeInner, c.Eps)
		m.round(m.in.f)
		mulAll(prod{&y.open, m.in, m.open}, prod{&y.up, m.in, m.wide})
		silu(m.open)
		mul(m.inner.f, m.open, m.wide, 1)
		m.round(m.inner.f)
		y.down.mul(m.inner, m.out)
		rmsNorm(m.out, m.out, y.afterDown, c.PostEps)
		axpy(m.x, m.out, 1)
		if slices.Contains(m.taps, i) {
			m.tapped = append(m.tapped, m.x...)
		}
	}
	if !want {
		return nil, nil
	}
	rmsNorm(m.in.f, m.x, m.norm, c.Eps)
	m.round(m.in.f)
	m.head.mul(m.in, m.logits)
	for i, v := range m.logits {
		m.logits[i] = float32(c.SoftCap * math.Tanh(float64(v)*c.OutScale/c.SoftCap))
	}
	return m.logits, nil
}

// attend sets m.out to what y's attention makes of m.in.
func (m *muse) attend(y *museLayer) {
	c, d := m.c, m.c.HeadDim
	key, value := y.keys.add(), y.values.add()
	m.round(m.in.f)
	mulAll(prod{&y.q, m.in, m.q}, prod{&y.k, m.in, key}, prod{&y.v, m.in, value}, prod{&y.gate, m.in, m.gate})
	one := m.ones[:d]
	for i := 0; i < len(key); i += d {
		rmsNorm(key[i:i+d], key[i:i+d], one, c.Eps)
		if y.turns {
			rotate(key[i:i+d], m.cos, m.sin)
		}
	}
	if m.rounds {
		for i := range key {
			key[i], value[i] = fromF16(toF16(key[i])), fromF16(toF16(value[i]))
		}
	}
	first := 0
	if y.window > 0 {
		first = max(0, y.keys.n-y.window)
	}
	n, group := y.keys.n-first, c.Heads/c.KVHeads
	if len(m.weights) < c.Heads*n {
		m.weights = make([]float32, 2*c.Heads*n)
	}
	par(c.Heads, func(h int) {
		q, out, weights := m.q[h*d:][:d], m.attn.f[h*d:][:d], m.weights[h*n:][:n]
		rmsNorm(q, q, one, c.Eps)
		mul(q, q, one, float32(c.QueryScale))
		if y.turns {
			rotate(q, m.cos, m.sin)
		}
		if m.rounds {
			for i, v := range q {
				q[i] = fromF16(toF16(v))
			}
		}
		scale, at := float32(1/math.Sqrt(float64(d))), h/group*d
		for i := range weights {
			weights[i] = dot(q, y.keys.at(first + i)[at:][:d]) * scale
		}
		if m.rounds {
			roundedSoftmax(weights, first)
		} else {
			softmax(weights)
		}
		clear(out)
		for i, w := range weights {
			axpy(out, y.values.at(first + i)[at:][:d], w)
		}
		gate := m.gate[h*d:][:d]
		sigmoid(gate)
		mul(out, out, gate, 1)
	})
	m.round(m.attn.f)
	y.o.mul(m.attn, m.out)
}

// roundedSoftmax is softmax with each weight rounded to f16 when the cards do it: by the highest score of its stretch of the cache up to
// the end of its page. x[0] is the score of token first.
func roundedSoftmax(x []float32, first int) {
	all := slices.Max(x)
	var sum, high float32
	for from, to := 0, 0; from < len(x); from = to {
		page := (first + from) / pageTokens
		to = min(len(x), (page+1)*pageTokens-first)
		most := slices.Max(x[from:to])
		if from == 0 || page%museStretch == 0 {
			high = most
		}
		high = max(high, most)
		by := float32(math.Exp(float64(high - all)))
		for i, v := range x[from:to] {
			w := float32(math.Exp(float64(v - high)))
			sum += w * by
			x[from+i] = fromF16(toF16(w)) * by
		}
	}
	for i := range x {
		x[i] /= sum
	}
}

func (m *muse) round(x []float32) {
	if m.rounds {
		roundInt8(x)
	}
}

// roundInt8 gives x the values it has as int8 with one scale.
func roundInt8(x []float32) {
	var most float32
	for _, v := range x {
		most = max(most, v, -v)
	}
	scale := fromF16(toF16(max(most/127, 1.0/(1<<24))))
	for i, v := range x {
		x[i] = float32(max(-127, min(127, math.RoundToEven(float64(v/scale))))) * scale
	}
}
