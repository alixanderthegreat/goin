package main

import (
	"encoding/binary"
	"math"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
)

//go:noescape
func dotQ4(scales, blocks *byte, xq *int8, xs *float32, fix *int32, groups int) float32

//go:noescape
func dot8(a, b *float32, n int) float32

//go:noescape
func dot4x3(w *float32, wide int, x *float32, apart int, n int, y *[12]float32)

//go:noescape
func dot4x6wide(w *float32, wide int, x *float32, apart int, n int, y *[24]float32)

func cpuid(leaf, sub uint32) (b, c uint32)
func xgetbv() uint32

// wide512 is whether the processor and the system have AVX-512, and what of it the kernels use. All else needs AVX2 alone.
var wide512 = func() bool {
	const keeps = 1 << 27             // in c of leaf 1: xgetbv is there
	const has = 1<<16 | 1<<17 | 1<<30 // in b of leaf 7: F, DQ and BW
	if _, c := cpuid(1, 0); c&keeps == 0 || xgetbv()&0xe6 != 0xe6 {
		return false
	}
	b, _ := cpuid(7, 0)
	return b&has == has
}()

//go:noescape
func dotBF8(a *byte, b *float32, n int) float32

//go:noescape
func mul8(dst, a, b *float32, k float32, n int)

//go:noescape
func muladd8(dst, a, b *float32, k float32, n int)

//go:noescape
func state8(s, x, acc *float32, a, b, c float32, n int)

//go:noescape
func sumRows32(sum *[32]float32, rows, k *float32, n int)

//go:noescape
func exp8(x *float32, c *[14]float32, n int)

//go:noescape
func quant32(q *int8, x *float32) (big float32, sum int32)

//go:noescape
func look16(dst *float32, codes *byte, table *[16]float32, n int)

//go:noescape
func axpy8(dst, x *float32, k float32, n int)

//go:noescape
func sigmoid8(x *float32, c *[14]float32, n int)

// expConst is sigmoid8's constants: exp's input range, log2(e), -ln2 in two parts, and 1/6! down to 1.
var expConst = [14]float32{-87, 88, 1.44269504, -0.693359375, 0.000212194440,
	1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1}

// group is the number of weights that share a scale in a Q4 row. A row is its groups' f32 scales,
// then 16 bytes a group: weight i, as q+8, in the low half of byte i, weight i+16 in the high half.
const group = 32

func groupsOf(cols int) int   { return (cols + group - 1) / group }
func q4RowBytes(cols int) int { return groupsOf(cols) * 20 }

// vec is a matrix product's input: the f32 values, and once quantized, int8 codes with a scale a group.
type vec struct {
	f   []float32
	q   []int8
	s   []float32
	fix []int32 // 8 * the group's code sum, what the weights' +8 adds
}

func newVec(n int) *vec {
	g := groupsOf(n)
	return &vec{f: make([]float32, n), q: make([]int8, g*group), s: make([]float32, g), fix: make([]int32, g)}
}

// quantize sets the codes from f. A product with a Q4 matrix needs it; the others read f.
func (v *vec) quantize() {
	for g := range v.s {
		part := v.f[g*group:]
		if len(part) < group {
			part = append(make([]float32, 0, group), part...)[:group]
		}
		big, sum := quant32(&v.q[g*group], &part[0])
		v.s[g], v.fix[g] = big/127, 8*sum
	}
}

// mat is a rows*cols matrix in one of several forms, normally a view of the mapped file.
type mat struct {
	rows, cols int
	q4         []byte
	bf         []byte
	f          []float32

	t *trellis

	f4, scales, offsets []byte
	fine                bool // an f4 matrix's weights are not rounded to bf16, as on the cards
}

// f4Group is how many weights share a scale and an offset in a matrix of Meta's: a weight is (code + offset) * scale, as a bf16.
// A byte holds two codes, the first in its low half.
const f4Group = 256

// f4Row writes row i of an f4 matrix to dst.
func (m *mat) f4Row(i int, dst []float32) {
	groups := m.cols / f4Group
	codes := m.f4[i*m.cols/2:][:m.cols/2]
	for g := range groups {
		at := 2 * (i*groups + g)
		scale, offset := fromF16(binary.LittleEndian.Uint16(m.scales[at:])), fromF16(binary.LittleEndian.Uint16(m.offsets[at:]))
		var value [16]float32
		for q := range value {
			if value[q] = (float32(q) + offset) * scale; !m.fine {
				value[q] = roundBF16(value[q])
			}
		}
		look16(&dst[g*f4Group:][:f4Group][0], &codes[g*f4Group/2:][:f4Group/2][0], &value, f4Group/2)
	}
}

// part is the n rows of m from first on.
func (m *mat) part(first, n int) mat {
	p := mat{rows: n, cols: m.cols, fine: m.fine}
	switch {
	case m.t != nil:
		p.t = m.t.part(first, n, m.cols)
	case m.q4 != nil:
		p.q4 = m.q4[first*q4RowBytes(m.cols):][:n*q4RowBytes(m.cols)]
	case m.f4 != nil:
		k := m.cols / f4Group * 2
		p.f4, p.scales, p.offsets = m.f4[first*m.cols/2:][:n*m.cols/2], m.scales[first*k:][:n*k], m.offsets[first*k:][:n*k]
	case m.bf != nil:
		p.bf = m.bf[first*m.cols*2:][:n*m.cols*2]
	default:
		p.f = m.f[first*m.cols:][:n*m.cols]
	}
	return p
}

// row writes row i of m to dst as f32.
func (m *mat) row(i int, dst []float32) {
	if m.t != nil {
		m.t.row(i, dst[:m.cols])
		return
	}
	r := m.part(i, 1)
	switch {
	case r.q4 != nil:
		codes := r.q4[4*groupsOf(m.cols):]
		for j := range dst[:m.cols] {
			g, k := j/group, j%group
			c := codes[g*16+k%16] >> (k / 16 * 4) & 15
			dst[j] = float32(int(c)-8) * math.Float32frombits(binary.LittleEndian.Uint32(r.q4[4*g:]))
		}
	case r.f4 != nil:
		r.f4Row(0, dst)
	case r.bf != nil:
		for j := range dst[:m.cols] {
			dst[j] = bf16(r.bf[2*j:])
		}
	default:
		copy(dst, r.f)
	}
}

func bf16(b []byte) float32 {
	return math.Float32frombits(uint32(binary.LittleEndian.Uint16(b)) << 16)
}

func dot(a, b []float32) float32 {
	n := len(a) &^ 7
	b = b[:len(a)]
	var s float32
	if n > 0 {
		s = dot8(&a[0], &b[0], n)
	}
	for i := n; i < len(a); i++ {
		s += a[i] * b[i]
	}
	return s
}

func axpy(dst, x []float32, k float32) {
	n := len(dst) &^ 7
	x = x[:len(dst)]
	if n > 0 {
		axpy8(&dst[0], &x[0], k, n)
	}
	for i := n; i < len(dst); i++ {
		dst[i] += x[i] * k
	}
}

// sigmoid replaces x with its sigmoid; silu, with x*sigmoid(x).
func sigmoid(x []float32) {
	n := len(x) &^ 7
	if n > 0 {
		sigmoid8(&x[0], &expConst, n)
	}
	for i := n; i < len(x); i++ {
		x[i] = sig(x[i])
	}
}

func silu(x []float32) {
	var tmp [256]float32
	for len(x) > 0 {
		n := min(len(x), len(tmp))
		copy(tmp[:n], x)
		sigmoid(tmp[:n])
		mul(x[:n], x[:n], tmp[:n], 1)
		x = x[n:]
	}
}

// softmax replaces x with its softmax.
func softmax(x []float32) {
	if len(x) == 0 {
		return
	}
	top := x[0]
	for _, v := range x {
		top = max(top, v)
	}
	for i := range x {
		x[i] -= top
	}
	n := len(x) &^ 7
	if n > 0 {
		exp8(&x[0], &expConst, n)
	}
	for i := n; i < len(x); i++ {
		x[i] = float32(math.Exp(float64(x[i])))
	}
	var sum float64
	for _, v := range x {
		sum += float64(v)
	}
	for i := range x {
		x[i] *= float32(1 / sum)
	}
}

// mul sets dst to a*b*k, element by element; muladd adds that to dst.
func mul(dst, a, b []float32, k float32) {
	n := len(dst) &^ 7
	a, b = a[:len(dst)], b[:len(dst)]
	if n > 0 {
		mul8(&dst[0], &a[0], &b[0], k, n)
	}
	for i := n; i < len(dst); i++ {
		dst[i] = a[i] * b[i] * k
	}
}

func muladd(dst, a, b []float32, k float32) {
	n := len(dst) &^ 7
	a, b = a[:len(dst)], b[:len(dst)]
	if n > 0 {
		muladd8(&dst[0], &a[0], &b[0], k, n)
	}
	for i := n; i < len(dst); i++ {
		dst[i] += a[i] * b[i] * k
	}
}

// stateRow does s = a*s + b*x, then acc += c*s.
func stateRow(s, x, acc []float32, a, b, c float32) {
	n := len(s) &^ 7
	x, acc = x[:len(s)], acc[:len(s)]
	if n > 0 {
		state8(&s[0], &x[0], &acc[0], a, b, c, n)
	}
	for i := n; i < len(s); i++ {
		s[i] = a*s[i] + b*x[i]
		acc[i] += c * s[i]
	}
}

func sig(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

// mulRows sets y[i] to row first+i of m times x.
func (m *mat) mulRows(first int, x *vec, y []float32) {
	if m.bf != nil {
		n := m.cols &^ 7
		for i := range y {
			row, s := m.bf[(first+i)*m.cols*2:][:m.cols*2], float32(0)
			if n > 0 {
				s = dotBF8(&row[0], &x.f[:n][0], n)
			}
			for j := n; j < m.cols; j++ {
				s += bf16(row[2*j:]) * x.f[j]
			}
			y[i] = s
		}
		return
	}
	if m.f4 != nil {
		row := make([]float32, m.cols)
		for i := range y {
			m.f4Row(first+i, row)
			y[i] = dot(row, x.f)
		}
		return
	}
	if m.q4 == nil {
		for i := range y {
			at := (first + i) * m.cols
			y[i] = dot(m.f[at:at+m.cols], x.f)
		}
		return
	}
	g, stride := groupsOf(m.cols), q4RowBytes(m.cols)
	if len(x.s) != g {
		panic("a vector of the wrong length")
	}
	for i := range y {
		row := m.q4[(first+i)*stride:][:stride]
		y[i] = dotQ4(&row[0], &row[4*g], &x.q[0], &x.s[0], &x.fix[0], g)
	}
}

func (m *mat) mul(x *vec, y []float32) { mulAll(prod{m, x, y}) }

type prod struct {
	m *mat
	x *vec
	y []float32
}

// mulAll does several products in one parallel run, so the workers wake once for all of them.
// The work is one line of weights, cut in equal pieces; a row goes with the piece its start is in.
func mulAll(ps ...prod) {
	ps = slices.DeleteFunc(slices.Clone(ps), func(p prod) bool {
		if p.m.t == nil {
			return false
		}
		z := p.m.t.turned(p.x.f)
		par(p.m.rows/trellisBlock, func(b int) { p.m.t.mulBlock(b, z, p.y[b*trellisBlock:][:trellisBlock]) })
		return true
	})
	if len(ps) == 0 {
		return
	}
	total := 0
	for _, p := range ps {
		total += p.m.rows * p.m.cols
	}
	pieces := 1
	if total >= 100_000 {
		pieces = 4 * workers
	}
	step := total/pieces + 1
	par(pieces, func(i int) {
		lo, hi := i*step, (i+1)*step
		for _, p := range ps {
			c := p.m.cols
			first, last := min((max(lo, 0)+c-1)/c, p.m.rows), min((max(hi, 0)+c-1)/c, p.m.rows)
			p.m.mulRows(first, p.x, p.y[first:last])
			lo, hi = lo-p.m.rows*c, hi-p.m.rows*c
		}
	})
}

var workers = runtime.GOMAXPROCS(0)

type job struct {
	f    func(int)
	n    int
	next atomic.Int64
	wg   sync.WaitGroup
}

var jobs = func() chan *job {
	c := make(chan *job, workers)
	for range workers - 1 {
		go func() {
			for j := range c {
				j.run()
				j.wg.Done()
			}
		}()
	}
	return c
}()

func (j *job) run() {
	for i := int(j.next.Add(1)) - 1; i < j.n; i = int(j.next.Add(1)) - 1 {
		j.f(i)
	}
}

// par runs f(0..n-1) over the workers and returns when all are done. f must not call par.
func par(n int, f func(int)) {
	j := &job{f: f, n: n}
	helpers := min(workers, n) - 1
	j.wg.Add(max(helpers, 0))
	for range helpers {
		jobs <- j
	}
	j.run()
	j.wg.Wait()
}
