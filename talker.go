package main

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"
	"sync"

	"github.com/alixanderthegreat/goin/cuda"
)

const (
	talkRoom   = 1500 // the most places in a turn: what the attention kernel takes
	talkUnit   = 25   // the sound tokens of a second
	talkWindow = 16   // the tokens that count as repeated
)

// talker is what MiniCPM-o speaks with: a small Llama that reads what the language model writes, each token beside what the model made
// of it, and writes sound tokens. It is on a card with other parts, and uses its memory and stream.
type talker struct {
	whisper // for its products and its attention
	mu      sync.Mutex
	words   *tensor   // on the host: a text token's vector
	sounds  []float32 // and a sound token's
	size    int       // the sound tokens, of which the last one ends a turn
	in      int       // values in the language model's state

	stateIn, stateOut halfMat // from its state to a vector
	layers            []talkLayer
	last              cuda.Buf // the norm before the head
	cos, sin, up      cuda.Buf
	eps               float32
}

type talkLayer struct {
	before, after  cuda.Buf // norms
	self           whisperAttention
	gate, up, down halfMat
}

// turnSaid is a turn being spoken.
type turnSaid struct {
	keys, values []cuda.Buf // by layer
	at           int        // places so far
	random       *rand.Rand // nil takes the likeliest token
}

type talkerConfig struct {
	Kind     string `json:"model_type"`
	Backbone string `json:"backbone_model"`
	Merge    string `json:"condition_type"`
	Act      string `json:"hidden_act"`
	Hidden   int    `json:"hidden_size"`
	Inner    int    `json:"intermediate_size"`
	Heads    int    `json:"num_attention_heads"`
	KV       int    `json:"num_key_value_heads"`
	Layers   int    `json:"num_hidden_layers"`
	In       int    `json:"llm_dim"`
	Sounds   int    `json:"num_audio_tokens"`
	Words    int    `json:"num_text_tokens"`
	Books    int    `json:"num_vq"`
	Projects string `json:"projector_type"`
	Norm     bool   `json:"normalize_projected_hidden"`
	NormType string `json:"normalize_projected_hidden_type"`
	Start    int    `json:"audio_bos_token_id"`
	End      int    `json:"text_eos_token_id"`
}

func (c *talkerConfig) fits() bool {
	return c.Kind == "minicpmtts" && c.Backbone == "llama" && c.Merge == "tokens_and_hidden_merge" && c.Act == "silu" && c.Heads > 0 && c.KV == c.Heads &&
		c.Hidden == c.Heads*whisperHead && c.Inner > 0 && c.Layers > 0 && c.In > 0 && c.Sounds > 1 && c.Books == 1 && c.Projects == "mlp" &&
		c.Norm && c.NormType == "l2_norm" && c.Start < c.Words && c.End < c.Words
}

// loadTalker puts the talker of the checkpoint in dir on a card. It gives nil if it has none.
func loadTalker(dir string, on *board) (*talker, *talkerConfig, error) {
	var file struct {
		Voice *talkerConfig `json:"tts_config"`
	}
	l, err := openParts(dir, &file)
	if err != nil {
		return nil, nil, err
	}
	c := file.Voice
	if c == nil || l.tensors["tts.model.norm.weight"] == nil {
		return nil, nil, nil
	}
	if !c.fits() {
		return nil, nil, fmt.Errorf("%s: unsupported voice", dir)
	}
	n := c.Hidden
	t := &talker{size: c.Sounds, in: c.In, eps: 1e-6}
	t.whisper = whisper{c: &whisperConfig{Hidden: n}, g: &board{d: on.d, s: on.s}, row: make([]float32, c.Sounds)}
	err = on.d.Do(func() (err error) {
		g := t.g
		if g.k, err = g.d.Talker(); err != nil {
			return fmt.Errorf("the voice: %w", err)
		}
		u := whisperLoader{l: l, g: g, n: n}
		t.words = l.find("tts.emb_text.weight", c.Words, n)
		if x := l.find("tts.emb_code.0.weight", c.Sounds, n); x != nil {
			t.sounds = x.floats()
		}
		t.stateIn, t.stateOut = u.matrix("tts.projector_semantic.linear1", n, c.In, c.In, true), u.matrix("tts.projector_semantic.linear2", n, n, n, true)
		for i := range c.Layers {
			name := "tts.model.layers." + strconv.Itoa(i) + "."
			m := func(what string, out, in int) halfMat { return u.matrix(name+what, out, in, in, false) }
			t.layers = append(t.layers, talkLayer{
				before: u.vector(name+"input_layernorm.weight", n), after: u.vector(name+"post_attention_layernorm.weight", n),
				self: whisperAttention{q: m("self_attn.q_proj", n, n), k: m("self_attn.k_proj", n, n), v: m("self_attn.v_proj", n, n), o: m("self_attn.o_proj", n, n)},
				gate: m("mlp.gate_proj", c.Inner, n), up: m("mlp.up_proj", c.Inner, n), down: m("mlp.down_proj", n, c.Inner)})
		}
		t.last = u.vector("tts.model.norm.weight", n)
		if head := normedRows(l, "tts.head_code.0", c.Sounds, n); head != nil {
			t.head = halfMat{out: c.Sounds, in: n, w: g.halves(head)}
		}
		cos, sin := turnsUpTo(talkRoom, whisperHead)
		t.cos, t.sin = g.floats(cos), g.floats(sin)
		t.x, t.normed, t.seen, t.q = g.alloc(talkRoom*max(n, c.In)), g.alloc(talkRoom*n), g.alloc(talkRoom*n), g.alloc(talkRoom*n)
		t.wide, t.up, t.logits = g.alloc(talkRoom*c.Inner), g.alloc(talkRoom*c.Inner), g.alloc(c.Sounds)
		return errors.Join(l.err, g.err)
	})
	if err != nil {
		return nil, nil, err
	}
	return t, c, nil
}

// normedRows gives a matrix that is stored as the direction of every row and its length, as PyTorch's weight_norm does.
func normedRows(l *loader, name string, rows, cols int) []float32 {
	long, way := l.find(name+".parametrizations.weight.original0", rows, 1), l.find(name+".parametrizations.weight.original1", rows, cols)
	if long == nil || way == nil {
		return nil
	}
	return scaleRows(long.floats(), way.floats(), cols)
}

func scaleRows(long, way []float32, cols int) []float32 {
	par(len(long), func(i int) {
		row, sum := way[i*cols:][:cols], 0.0
		for _, x := range row {
			sum += float64(x) * float64(x)
		}
		by := float32(float64(long[i]) / math.Sqrt(sum))
		for j := range row {
			row[j] *= by
		}
	})
	return way
}

// turnsUpTo gives the cosines and sines that the first places turn a head by.
func turnsUpTo(places, head int) (cos, sin []float32) {
	half := head / 2
	cos, sin = make([]float32, places*half), make([]float32, places*half)
	for i := range half {
		f := float32(1 / math.Pow(10000, float64(2*i)/float64(head)))
		for at := range places {
			s, c := math.Sincos(float64(float32(at) * f))
			sin[at*half+i], cos[at*half+i] = float32(s), float32(c)
		}
	}
	return cos, sin
}

// open makes room for one turn at a time.
func (t *talker) open(random *rand.Rand) (*turnSaid, error) {
	k := &turnSaid{random: random}
	return k, t.g.d.Do(func() error {
		for range t.layers {
			k.keys, k.values = append(k.keys, t.g.alloc(talkRoom*t.c.Hidden)), append(k.values, t.g.alloc(talkRoom*t.c.Hidden))
		}
		return t.g.err
	})
}

// read gives the vectors of a turn's next words, with the language model's state at each. Those of marks, which have no state, follow.
func (t *talker) read(words []int, states []float32, marks []int, on func(func() error) error) ([]float32, error) {
	n, rows := t.c.Hidden, len(words)
	if len(states) != rows*t.in || rows+len(marks) > talkRoom {
		return nil, fmt.Errorf("%d words with %d values, and %d marks", rows, len(states), len(marks))
	}
	x := make([]float32, (rows+len(marks))*n)
	if rows > 0 {
		err := on(func() error {
			t.g.s.Upload(t.x, states)
			t.mul(&t.stateIn, t.x, t.normed, rows)
			if err := t.g.s.Sync(); err != nil {
				return err
			}
			if err := cuda.Download(x[:rows*n], t.normed); err != nil {
				return err
			}
			for i, v := range x[:rows*n] {
				x[i] = max(v, 0)
			}
			t.g.s.Upload(t.x, x[:rows*n])
			t.mul(&t.stateOut, t.x, t.normed, rows)
			if err := t.g.s.Sync(); err != nil {
				return err
			}
			return cuda.Download(x[:rows*n], t.normed)
		})
		if err != nil {
			return nil, err
		}
	}
	own := make([]float32, n)
	for i := range rows + len(marks) {
		row, id := x[i*n:][:n], 0
		if i < rows {
			id = words[i]
			sum := 0.0
			for _, v := range row {
				sum += float64(v) * float64(v)
			}
			by := float32(1 / max(math.Sqrt(sum), 1e-12))
			for j := range row {
				row[j] *= by
			}
		} else {
			id = marks[i-rows]
		}
		if id < 0 || id >= t.words.rows {
			return nil, fmt.Errorf("the voice has no token %d", id)
		}
		t.words.row(id, own)
		axpy(row, own, 1)
	}
	return x, nil
}

// say reads the vectors x and gives the sound tokens that follow, fewer than most of them: the last one is drawn but not said, as the
// reference has it. It ends sooner where the voice does, but not before least tokens.
func (t *talker) say(k *turnSaid, x []float32, least, most int, temperature, penalty float64, on func(func() error) error) (said []int, ended bool, err error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	n := t.c.Hidden
	if len(x) == 0 || k.at+len(x)/n+most > talkRoom {
		return nil, false, errors.New("the turn is too long to speak")
	}
	for i := range most {
		if err := on(func() error { return t.step(k, x) }); err != nil {
			return nil, false, err
		}
		k.at += len(x) / n
		if i < least {
			t.row[t.size-1] = float32(math.Inf(-1))
		}
		id := pickSound(t.row, said, temperature, penalty, k.random)
		if id == t.size-1 {
			return said, true, nil
		}
		if i == most-1 {
			break
		}
		said = append(said, id)
		x = t.sounds[id*n:][:n]
	}
	return said, false, nil
}

// step runs the layers on vectors that follow the turn's others, and leaves the logits after the last in t.row.
func (t *talker) step(k *turnSaid, x []float32) error {
	g, s, n, rows := t.g, t.g.s, t.c.Hidden, len(x)/t.c.Hidden
	old, half := cuda.Buf(4*k.at*n), whisperHead/2
	cos, sin := t.cos+cuda.Buf(4*k.at*half), t.sin+cuda.Buf(4*k.at*half)
	norm := func(x, w cuda.Buf, rows int) {
		s.Launch(g.k["encoder_norm"], cuda.Grid{X: rows, Block: 128}, x, w, t.normed, n, t.eps, 0, float32(1))
	}
	turn := func(x cuda.Buf) {
		s.Launch(g.k["vision_rope"], cuda.Over(rows*n/2, 256), x, cos, sin, n/whisperHead, half, rows*n/2)
	}
	s.Upload(t.x, x)
	for i := range t.layers {
		l := &t.layers[i]
		a := l.self
		a.keys, a.value = k.keys[i], k.values[i]
		norm(t.x, l.before, rows)
		t.mul(&a.q, t.normed, t.q, rows)
		t.mul(&a.k, t.normed, a.keys+old, rows)
		t.mul(&a.v, t.normed, a.value+old, rows)
		turn(t.q)
		turn(a.keys + old)
		t.attend(&a, rows, k.at+rows, k.at)
		norm(t.x, l.after, rows)
		t.mul(&l.gate, t.normed, t.wide, rows)
		t.mul(&l.up, t.normed, t.up, rows)
		s.Launch(g.k["encoder_gate"], cuda.Over(rows*l.up.out, 256), t.wide, t.up, rows*l.up.out, 1)
		t.mul(&l.down, t.wide, t.seen, rows)
		t.add(t.seen, rows)
	}
	norm(t.x+cuda.Buf(4*(rows-1)*n), t.last, 1)
	t.mul(&t.head, t.normed, t.logits, 1)
	if err := s.Sync(); err != nil {
		return err
	}
	return cuda.Download(t.row, t.logits)
}

// pickSound draws a token. Those among the last ones said become less likely each time they were.
func pickSound(logits []float32, said []int, temperature, penalty float64, random *rand.Rand) int {
	for i, x := range logits {
		logits[i] = x / float32(temperature)
	}
	repeated(logits, said, penalty)
	best := 0
	for i, x := range logits {
		if x > logits[best] {
			best = i
		}
	}
	if random == nil {
		return best
	}
	sum, high := 0.0, float64(logits[best])
	for _, x := range logits {
		sum += math.Exp(float64(x) - high)
	}
	at := random.Float64() * sum
	for i, x := range logits {
		if at -= math.Exp(float64(x) - high); at < 0 {
			return i
		}
	}
	return best
}

// repeated makes those among the last tokens said less likely, each time they were.
func repeated(logits []float32, said []int, penalty float64) {
	by := map[int]float32{}
	for _, id := range said[max(0, len(said)-talkWindow):] {
		if by[id] == 0 {
			by[id] = 1
		}
		by[id] *= float32(penalty)
	}
	for id, by := range by {
		if logits[id] < 0 {
			logits[id] *= by
		} else {
			logits[id] /= by
		}
	}
}
