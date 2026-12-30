package main

import (
	"cmp"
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

// drafter is a DFlash-2 model, which guesses a block of tokens at once from what some of the big model's layers made of the tokens
// before. It has no embeddings or head of its own. Of what it reads only keys and values are kept, so it can go back to any token.
type drafter struct {
	c            *draftConfig
	fc           mat // from the big model's layers, side by side, to one state
	state, norm  []float32
	layers       []draftLayer
	gate         mat // of the selector, which scores how well a token follows another
	before, then mat
	freq         []float32
	now          int  // how many tokens it has read
	rounds       bool // as on the cards: int4 products take inputs rounded to int8, and queries, weights, keys, values and the convolutions' inputs are f16
}

type draftLayer struct {
	q, k, v, o, open, up, down mat
	normQ, normK               []float32
	attn, inner                []float32 // norms
	attnMix, innerMix          draftMix
	keys, values               [][]float32
}

// draftMix is a convolution over a token and the one before it, around a layer's half: every channel has a weight for both, on the way in
// and on the way out, and to those the token's own state adds one for each group of channels.
type draftMix struct {
	base []float32 // [in, out][now, before][hidden]
	own  mat       // the same by group
}

type draftConfig struct {
	Kind      []string        `json:"architectures"`
	Vocab     int             `json:"vocab_size"`
	Hidden    int             `json:"hidden_size"`
	Inner     int             `json:"intermediate_size"`
	Layers    int             `json:"num_hidden_layers"`
	Heads     int             `json:"num_attention_heads"`
	KVHeads   int             `json:"num_key_value_heads"`
	HeadDim   int             `json:"head_dim"`
	Window    int             `json:"sliding_window"`
	Of        int             `json:"num_target_layers"`
	Types     []string        `json:"layer_types"`
	Eps       float64         `json:"rms_norm_eps"`
	Act       string          `json:"hidden_act"`
	Bias      bool            `json:"attention_bias"`
	Causal    *bool           `json:"is_causal"`
	OutScale  json.RawMessage `json:"output_multiplier"`
	SoftCap   json.RawMessage `json:"final_logit_softcapping"`
	EmbedSize json.RawMessage `json:"input_embedding_scale"`
	Rope      struct {
		Type  string  `json:"rope_type"`
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
	Draft struct {
		Block     int             `json:"block_size"`
		Mask      int             `json:"mask_token_id"`
		Taps      []int           `json:"target_layer_ids"`
		Taken     int             `json:"conv_kernel_size"`
		Group     int             `json:"conv_group_size"`
		Rank      int             `json:"selector_rank"`
		Top       int             `json:"selector_top_k"`
		OutScale  json.RawMessage `json:"output_multiplier"`
		SoftCap   json.RawMessage `json:"final_logit_softcapping"`
		EmbedSize json.RawMessage `json:"input_embedding_scale"`
	} `json:"dflash_config"`
	Stored struct {
		Method string `json:"quant_method"`
	} `json:"quantization_config"`
}

// check refuses what this drafter doesn't compute, and one that isn't for the model of of.
func (c *draftConfig) check(of *museConfig) error {
	d := &c.Draft
	for name, n := range map[string]int{
		"intermediate_size": c.Inner, "num_hidden_layers": c.Layers, "num_attention_heads": c.Heads, "num_key_value_heads": c.KVHeads,
		"head_dim": c.HeadDim, "sliding_window": c.Window, "conv_group_size": d.Group, "selector_rank": d.Rank,
	} {
		if n <= 0 || n > 1<<20 {
			return fmt.Errorf("%s is missing or out of range: %d", name, n)
		}
	}
	for _, rule := range []struct {
		ok   bool
		what string
	}{
		{slices.Equal(c.Kind, []string{"DFlash2DraftModel"}), "architectures " + strings.Join(c.Kind, " ")},
		{c.Vocab == of.Vocab && c.Hidden == of.Hidden && c.Of == of.Layers, "a drafter for another model"},
		{c.Act == "silu", "hidden_act " + c.Act},
		{!c.Bias, "attention_bias"},
		{c.Causal != nil && !*c.Causal, "is_causal"},
		{c.OutScale == nil && c.SoftCap == nil && c.EmbedSize == nil && d.OutScale == nil && d.SoftCap == nil && d.EmbedSize == nil,
			"scaled embeddings or logits"},
		{c.Stored.Method == "" || c.Stored.Method == "fractional_q4", "quant_method " + c.Stored.Method},
		{c.Rope.Type == "default" && c.Rope.Theta > 0, "rope_type " + strconv.Quote(c.Rope.Type)},
		{c.Eps > 0, "rms_norm_eps missing"},
		{len(c.Types) == c.Layers && !slices.ContainsFunc(c.Types, func(s string) bool { return s != "sliding_attention" }), "layer_types"},
		{c.Heads%c.KVHeads == 0 && c.HeadDim%2 == 0, "num_attention_heads or head_dim"},
		{d.Block > 1 && d.Block <= min(64, c.Window), "block_size"},
		{d.Taken == 2 && c.Hidden%d.Group == 0, "conv_kernel_size or conv_group_size"},
		{d.Top > 0 && d.Top <= c.Vocab, "selector_top_k"},
		{d.Mask >= 0 && d.Mask < c.Vocab, "mask_token_id"},
		{len(d.Taps) > 0 && len(d.Taps) <= of.Layers && slices.IsSorted(d.Taps) && len(slices.Compact(slices.Clone(d.Taps))) == len(d.Taps) &&
			d.Taps[0] >= 0 && d.Taps[len(d.Taps)-1] < of.Layers, "target_layer_ids"},
	} {
		if !rule.ok {
			return errors.New("unsupported: " + rule.what)
		}
	}
	return nil
}

// loadDrafter reads the drafter in dir, which has to be for the model of of.
func loadDrafter(dir string, of *museConfig) (*drafter, error) {
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	c := &draftConfig{}
	if err == nil {
		if err = json.Unmarshal(data, c); err == nil {
			err = c.check(of)
		}
		if err != nil {
			err = fmt.Errorf("%s: %w", path, err)
		}
	}
	if err != nil {
		return nil, err
	}
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	n, heads, shared, rank := c.Hidden, c.Heads*c.HeadDim, c.KVHeads*c.HeadDim, c.Draft.Rank
	mix := func(at string) draftMix {
		base := l.plain(at+".base_kernel", 4, n)
		x := draftMix{own: l.plain(at+".kernel_projection.weight", 4*n/c.Draft.Group, n), base: make([]float32, 4*n)}
		if l.err == nil {
			for i := range 4 {
				base.row(i, x.base[i*n:][:n])
			}
		}
		return x
	}
	d := &drafter{c: c,
		fc:     l.weight("fc.weight", n, len(c.Draft.Taps)*n),
		state:  l.vector("hidden_norm.weight", n, 0),
		norm:   l.vector("norm.weight", n, 0),
		gate:   l.plain("candidate_selector.hidden_projection.weight", rank, n),
		before: l.plain("candidate_selector.predecessor_codebook", c.Vocab, rank),
		then:   l.plain("candidate_selector.successor_codebook", c.Vocab, rank),
	}
	for i := 0; i < c.Layers && l.err == nil; i++ {
		at := "layers." + strconv.Itoa(i) + "."
		d.layers = append(d.layers, draftLayer{
			q:        l.weight(at+"self_attn.q_proj.weight", heads, n),
			k:        l.weight(at+"self_attn.k_proj.weight", shared, n),
			v:        l.weight(at+"self_attn.v_proj.weight", shared, n),
			o:        l.weight(at+"self_attn.o_proj.weight", n, heads),
			open:     l.weight(at+"mlp.gate_proj.weight", c.Inner, n),
			up:       l.weight(at+"mlp.up_proj.weight", c.Inner, n),
			down:     l.weight(at+"mlp.down_proj.weight", n, c.Inner),
			normQ:    l.vector(at+"self_attn.q_norm.weight", c.HeadDim, 0),
			normK:    l.vector(at+"self_attn.k_norm.weight", c.HeadDim, 0),
			attn:     l.vector(at+"input_layernorm.weight", n, 0),
			inner:    l.vector(at+"post_attention_layernorm.weight", n, 0),
			attnMix:  mix(at + "attention_conv"),
			innerMix: mix(at + "mlp_conv"),
		})
	}
	for name, t := range l.tensors {
		if !t.used {
			l.fail("%s: unsupported tensor %s", t.path, name)
		}
	}
	if l.err != nil {
		return nil, l.err
	}
	for i := range c.HeadDim / 2 {
		d.freq = append(d.freq, float32(math.Pow(c.Rope.Theta, -float64(2*i)/float64(c.HeadDim))))
	}
	return d, nil
}

// times gives m times x.
func (d *drafter) times(m *mat, x []float32) []float32 {
	v, y := newVec(m.cols), make([]float32, m.rows)
	copy(v.f, x)
	if d.rounds && m.f4 != nil {
		size := m.cols
		if m == &d.fc {
			size = d.c.Hidden // each layer's part by itself
		}
		for part := range slices.Chunk(v.f, size) {
			roundInt8(part)
		}
	}
	m.mul(v, y)
	return y
}

// turned norms the heads in x, and turns them by the position.
func (d *drafter) turned(x, norm []float32, pos int) []float32 {
	half := len(d.freq)
	cos, sin := make([]float32, half), make([]float32, half)
	for i, f := range d.freq {
		s, c := math.Sincos(float64(float32(pos) * f))
		sin[i], cos[i] = float32(s), float32(c)
	}
	for i := 0; i < len(x); i += 2 * half {
		rmsNorm(x[i:i+2*half], x[i:i+2*half], norm, d.c.Eps)
		rotate(x[i:i+2*half], cos, sin)
	}
	return d.half(x)
}

// read takes the next token: what the big model's layers made of it, side by side.
func (d *drafter) read(taps []float32) {
	x := d.times(&d.fc, taps)
	rmsNorm(x, x, d.state, d.c.Eps)
	for i := range d.layers {
		y := &d.layers[i]
		y.keys = append(y.keys[:d.now], d.turned(d.times(&y.k, x), y.normK, d.now))
		y.values = append(y.values[:d.now], d.half(d.times(&y.v, x)))
	}
	d.now++
}

// half gives x the values it has as f16, if d rounds.
func (d *drafter) half(x []float32) []float32 {
	if d.rounds {
		for i, v := range x {
			x[i] = fromF16(toF16(v))
		}
	}
	return x
}

// mixed convolves the block's rows, with the weights for the way in or out that own has of each.
func (m *draftMix) mixed(x, own [][]float32, out, group int) [][]float32 {
	y := make([][]float32, len(x))
	for t := range x {
		n := len(x[t])
		y[t] = make([]float32, n)
		for back := range min(2, t+1) {
			base, of := m.base[(2*out+back)*n:], own[t][(2*out+back)*n/group:]
			for i, v := range x[t-back] {
				y[t][i] += (base[i] + of[i/group]) * v
			}
		}
	}
	return y
}

// around runs f on the normed and mixed rows of x, and adds what that gives, mixed again.
func (d *drafter) around(m *draftMix, x [][]float32, norm []float32, f func([][]float32) [][]float32) {
	in, own := make([][]float32, len(x)), make([][]float32, len(x))
	for t := range x {
		in[t] = make([]float32, len(x[t]))
		rmsNorm(in[t], x[t], norm, d.c.Eps)
		own[t] = d.times(&m.own, d.half(slices.Clone(in[t])))
	}
	group := d.c.Draft.Group
	for t, y := range m.mixed(f(m.mixed(in, own, 0, group)), own, 1, group) {
		axpy(x[t], y, 1)
	}
}

func (d *drafter) attend(y *draftLayer, x [][]float32) [][]float32 {
	c, dim, group := d.c, d.c.HeadDim, d.c.Heads/d.c.KVHeads
	keys, values := y.keys[:d.now:d.now], y.values[:d.now:d.now]
	for t := range x {
		keys, values = append(keys, d.turned(d.times(&y.k, x[t]), y.normK, d.now+t)), append(values, d.half(d.times(&y.v, x[t])))
	}
	out := make([][]float32, len(x))
	for t := range x {
		q, found := d.turned(d.times(&y.q, x[t]), y.normQ, d.now+t), make([]float32, c.Heads*dim)
		first := max(0, d.now+t-c.Window+1)
		weights := make([]float32, len(keys)-first)
		for h := range c.Heads {
			at := h / group * dim
			for i := range weights {
				weights[i] = dot(q[h*dim:][:dim], keys[first+i][at:][:dim]) * float32(1/math.Sqrt(float64(dim)))
			}
			if d.rounds {
				roundedSoftmax(weights, first)
			} else {
				softmax(weights)
			}
			for i, w := range weights {
				axpy(found[h*dim:][:dim], values[first+i][at:][:dim], w)
			}
		}
		out[t] = d.times(&y.o, found)
	}
	return out
}

// states gives what the drafter makes of the block's places after the first, which has id. The block's keys and values aren't kept.
func (d *drafter) states(id int, embed *mat) [][]float32 {
	c := d.c
	x := make([][]float32, c.Draft.Block)
	for t := range x {
		x[t] = make([]float32, c.Hidden)
		embed.row(id, x[t]) // without the norm that the big model gives it
		id = c.Draft.Mask
	}
	for i := range d.layers {
		y := &d.layers[i]
		d.around(&y.attnMix, x, y.attn, func(x [][]float32) [][]float32 { return d.attend(y, x) })
		d.around(&y.innerMix, x, y.inner, func(x [][]float32) [][]float32 {
			for t := range x {
				open, wide := d.times(&y.open, x[t]), d.times(&y.up, x[t])
				silu(open)
				mul(open, open, wide, 1)
				x[t] = d.times(&y.down, open)
			}
			return x
		})
	}
	for t := range x {
		rmsNorm(x[t], x[t], d.norm, c.Eps)
	}
	return x[1:]
}

// path is the one line that the drafter's authors choose: for each place the one of the drafter's best that has the highest logit and
// follows the one before it best. The replies use fork instead.
func (d *drafter) path(id int, best [][]scored, gates [][]float32) []int {
	rank := d.c.Draft.Rank
	a, b, path := make([]float32, rank), make([]float32, rank), []int{}
	for t, all := range best {
		d.before.row(id, a)
		mul(a, a, gates[t], 1)
		top := float32(math.Inf(-1))
		for _, x := range all {
			d.then.row(x.id, b)
			if s := x.logit + dot(a, b); s > top {
				top, id = s, x.id
			}
		}
		path = append(path, id)
	}
	return path
}

// fork chooses up to most tokens that may follow id, in lines that part where the drafter isn't sure: always the likeliest of those
// that come right after one chosen before.
func (d *drafter) fork(id int, best [][]scored, gates [][]float32, most int) fork {
	type leaf struct {
		id, on, depth int
		chance        float64 // of all its line, as a logarithm
	}
	rank := d.c.Draft.Rank
	a, then := make([]float32, rank), make([][]float32, len(best))
	f, at, open := fork{ids: []int{id}, on: []int{-1}}, leaf{id: id}, []leaf(nil)
	for {
		if t := at.depth; t < len(best) {
			if then[t] == nil {
				then[t] = make([]float32, len(best[t])*rank)
				for i, x := range best[t] {
					d.then.row(x.id, then[t][i*rank:][:rank])
				}
			}
			d.before.row(at.id, a)
			mul(a, a, gates[t], 1)
			scores := make([]float32, len(best[t]))
			for i, x := range best[t] {
				scores[i] = draftTrust * (x.logit + dot(a, then[t][i*rank:][:rank]))
			}
			softmax(scores)
			for i, x := range scores {
				open = append(open, leaf{best[t][i].id, len(f.ids) - 1, t + 1, at.chance + math.Log(float64(x))})
			}
		}
		if len(f.ids) > most || len(open) == 0 {
			return f
		}
		next := 0
		for i, x := range open {
			if x.chance > open[next].chance {
				next = i
			}
		}
		at = open[next]
		open = slices.Delete(open, next, next+1)
		f.ids, f.on = append(f.ids, at.id), append(f.on, at.on)
	}
}

// draftTrust is how far to believe the drafter's own chances, which are too high: of real replies this kept the most.
const draftTrust = 0.6

// scored is a token with its logit.
type scored struct {
	id    int
	logit float32
}

// bestOf gives the n tokens with the highest logits, the first of equal ones.
func bestOf(logits []float32, n int) []scored {
	var best []scored
	for id, v := range logits {
		if len(best) == n && !(v > best[n-1].logit) {
			continue
		}
		at, _ := slices.BinarySearchFunc(best, v, func(x scored, v float32) int {
			if x.logit >= v {
				return -1
			}
			return cmp.Compare(v, x.logit)
		})
		if len(best) == n {
			best = best[:n-1]
		}
		best = slices.Insert(best, at, scored{id, v})
	}
	return best
}

// draft guesses the tokens after id, which is the one after all that it has read.
func (d *drafter) draft(id int, embed, head *mat) (path []int, logits [][]float32) {
	var best [][]scored
	var gates [][]float32
	for _, x := range d.states(id, embed) {
		logits = append(logits, d.times(head, x))
		best = append(best, bestOf(logits[len(logits)-1], d.c.Draft.Top))
		gates = append(gates, d.times(&d.gate, x))
	}
	return d.path(id, best, gates), logits
}
