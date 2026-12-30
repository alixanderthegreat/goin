package main

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// guess is the guesser's step on the CPU: it takes the streams after a token at the position at, and the next token. It
// gives the logits of the one after that, and leaves its own streams in m.x.
func (m *model) guess(streams []float32, id, at int) []float32 {
	c, p := m.c, m.mtp
	for i, f := range m.freq {
		s, co := math.Sincos(float64(float32(at) * f))
		m.sin[i], m.cos[i] = float32(s), float32(co)
	}
	token, embedded := newVec(c.Hidden), make([]float32, c.Hidden)
	m.embed.row(id, token.f)
	rmsNorm(token.f, token.f, p.normE, c.Eps)
	token.quantize()
	p.embed.mul(token, embedded)
	normed := make([]float32, len(streams))
	rmsNorm(normed, streams, p.normH, c.Eps)
	for i := 0; i < len(m.x); i += c.Hidden {
		copy(token.f, normed[i:])
		token.quantize()
		p.hidden.mul(token, m.x[i:i+c.Hidden])
		axpy(m.x[i:i+c.Hidden], embedded, 1)
	}
	m.mix(&p.layer.attnMix)
	p.layer.attn.step(m)
	m.addOut()
	m.mix(&p.layer.moeMix)
	m.experts(&p.layer)
	m.addOut()
	m.mix(&p.mixer)
	m.head.mul(m.in, m.logits)
	return m.logits
}

// TestGuess compares the card's guesser with the CPU's, once the card came to each place by steps, batches and checks
// that were partly taken back, on a sequence among others.
func TestGuess(t *testing.T) {
	index := card(t)
	for seed, layers := range [][]int{{5}, {2, 3}, {1, 3, 1}} {
		dir := makeModel(t, uint64(seed))
		cards := slices.Repeat([]int{index}, len(layers))
		a := mustDrafts(t, mustLoad(t, dir), cards, layers, 640, 9, 2)
		plain := mustDrafts(t, mustLoad(t, dir), cards, layers, 640, 9, 1).seqs[0]
		cpu := mustLoad(t, dir)
		const total = 400
		ids := testIDs(cpu.c, total+20, uint64(seed))
		want := [][]float32{nil} // before every token
		for i, id := range ids {
			before := slices.Clone(cpu.x)
			mustStep(t, cpu, id)
			after := slices.Clone(cpu.x)
			if i > 0 {
				want = append(want, slices.Clone(cpu.guess(before, id, i-1)))
			}
			copy(cpu.x, after)
		}
		r := rand.New(rand.NewPCG(uint64(seed), 5))
		q, other, last := a.seqs[0], a.seqs[1], len(layers)-1
		var dot, x, y float64
		same, n, done := 0, 0, 0
		for at := 0; at < total; {
			if r.IntN(3) == 0 { // the other one is elsewhere
				if _, err := other.check(fork{ids: ids[at%50:][:3]}); err != nil {
					t.Fatal(err)
				}
				if err := other.keep(rowsTo(1)); err != nil {
					t.Fatal(err)
				}
			}
			switch r.IntN(4) {
			case 3: // go on, and back to a mark
				k, err := q.save()
				if err != nil {
					t.Fatal(err)
				}
				must(fed(q.feed(t.Context(), ids[at+1:][:1+r.IntN(12)], true)))(t)
				if err := q.restore(k); err != nil {
					t.Fatal(err)
				}
				fallthrough
			case 0:
				must(q.step(ids[at], true))(t)
				at++
			case 1:
				size := 2 + r.IntN(9)
				must(fed(q.feed(t.Context(), ids[at:at+size], true)))(t)
				at += size
			default:
				size := 2 + r.IntN(7)
				right := 1 + r.IntN(size)
				tokens := slices.Clone(ids[at:][:size])
				for i := right; i < size; i++ {
					tokens[i] = (tokens[i] + 1) % 95
				}
				if _, err := q.check(fork{ids: tokens}); err != nil {
					t.Fatal(err)
				}
				if err := q.keep(rowsTo(right)); err != nil {
					t.Fatal(err)
				}
				at += right
			}
			for ; done < at; done++ {
				must(plain.step(ids[done], true))(t)
			}
			guess := func(q *seq) ([]float32, []int) { // the last one's logits
				var some []int
				err := q.lay(slices.Repeat([]int{ids[at]}, 4))
				if err == nil {
					err = q.on(last, func(g *gpu) (err error) { some, err = g.guess(ids[at], 4, 0); return err })
				}
				if err != nil {
					t.Fatal(err)
				}
				return q.parts[last].mtp.host, some
			}
			got, some := guess(q)
			from, others := guess(plain)
			if !slices.Equal(got, from) || !slices.Equal(some, others) {
				t.Fatalf("layers %v: other guesses after %d tokens than after single steps", layers, at)
			}
			if err := q.on(last, func(g *gpu) (err error) { _, err = g.guess(ids[at], 1, 0); return err }); err != nil {
				t.Fatal(err)
			}
			for i, w := range want[at] {
				g := float64(q.parts[last].mtp.host[i])
				dot, x, y = dot+g*float64(w), x+g*g, y+float64(w)*float64(w)
			}
			n++
			if argmax(want[at]) == some[0] {
				same++
			}
		}
		cosine := dot / math.Sqrt(x*y)
		t.Logf("layers %v: cosine %.6f, %d of %d first choices the same", layers, cosine, same, n)
		if !(cosine > 0.99) {
			t.Errorf("layers %v: cosine %v", layers, cosine)
		}
	}
}

func TestLikeliest(t *testing.T) {
	x := make([]float32, 40000)
	for i := range x {
		x[i] = float32(i%7) - 20
	}
	x[30000], x[7] = 3, 2
	id, chance := likeliest(x)
	sum := 0.0
	for _, v := range x {
		sum += math.Exp(float64(v) - 3)
	}
	if id != 30000 || math.Abs(chance-1/sum) > 1e-3 {
		t.Errorf("%d with %v, want 30000 with %v", id, chance, 1/sum)
	}
}
