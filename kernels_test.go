package main

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// TestDotQ4 checks the assembly against the same sum in plain Go, at the codes' extremes too.
func TestDotQ4(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, cols := range []int{8, 32, 80, 2048} {
		v := newVec(cols)
		for i := range v.f {
			v.f[i] = float32(r.NormFloat64())
			if i%5 == 0 {
				v.f[i] = float32(1-i%2*2) * 9
			}
		}
		v.quantize()
		g := groupsOf(cols)
		row := make([]byte, 16*g)
		scales := make([]float32, g)
		raw := make([]byte, 4*g)
		for i := range row {
			row[i] = byte(r.UintN(256))
			if i%3 == 0 {
				row[i] = 0xff * byte(i%2)
			}
		}
		var want float64
		for i := range g {
			scales[i] = r.Float32()
			b := math.Float32bits(scales[i])
			raw[4*i], raw[4*i+1], raw[4*i+2], raw[4*i+3] = byte(b), byte(b>>8), byte(b>>16), byte(b>>24)
			var sum int
			for j := range 16 {
				sum += (int(row[16*i+j]&15) - 8) * int(v.q[32*i+j])
				sum += (int(row[16*i+j]>>4) - 8) * int(v.q[32*i+j+16])
			}
			want += float64(sum) * float64(scales[i]) * float64(v.s[i])
		}
		got := float64(dotQ4(&raw[0], &row[0], &v.q[0], &v.s[0], &v.fix[0], g))
		if math.Abs(got-want) > 1e-5*(1+math.Abs(want))*float64(g) {
			t.Errorf("%d columns: %v, want %v", cols, got, want)
		}
	}
}

func TestSigmoid(t *testing.T) {
	x := make([]float32, 203)
	for i := range x {
		x[i] = float32(i-100) * 0.37
	}
	got := slices.Clone(x)
	sigmoid(got)
	for i := range x {
		if math.Abs(float64(got[i]-sig(x[i]))) > 3e-7 {
			t.Errorf("sigmoid(%v) = %v, want %v", x[i], got[i], sig(x[i]))
		}
	}
}

func BenchmarkMulQ4(b *testing.B) {
	m := mat{rows: 8192, cols: 2048, q4: make([]byte, 8192*q4RowBytes(2048))}
	x, y := newVec(2048), make([]float32, 8192)
	b.Run("one", func(b *testing.B) {
		for b.Loop() {
			m.mulRows(0, x, y)
		}
		b.ReportMetric(float64(b.N)*8192*2048/b.Elapsed().Seconds()/1e6, "Mweights/s")
	})
	b.Run("all", func(b *testing.B) {
		for b.Loop() {
			m.mul(x, y)
		}
		b.ReportMetric(float64(b.N)*8192*2048/b.Elapsed().Seconds()/1e6, "Mweights/s")
	})
}

// TestVectors checks each vector kernel against plain Go, at lengths with and without a tail.
func TestVectors(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	random := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		return x
	}
	for _, n := range []int{3, 8, 24, 37, 72, 128, 205} {
		a, b, c := random(n), random(n), random(n)
		check := func(what string, got []float32, want func(i int) float64) {
			t.Helper()
			for i := range got {
				if w := want(i); math.Abs(float64(got[i])-w) > 1e-6*(1+math.Abs(w)) {
					t.Fatalf("%s, length %d, at %d: %v, want %v", what, n, i, got[i], w)
				}
			}
		}
		A := func(i int) float64 { return float64(a[i]) }
		B := func(i int) float64 { return float64(b[i]) }
		C := func(i int) float64 { return float64(c[i]) }

		got := slices.Clone(c)
		mul(got, a, b, 0.7)
		check("mul", got, func(i int) float64 { return A(i) * B(i) * 0.7 })
		got = slices.Clone(c)
		muladd(got, a, b, 0.7)
		check("muladd", got, func(i int) float64 { return C(i) + A(i)*B(i)*0.7 })
		got = slices.Clone(c)
		axpy(got, a, 0.7)
		check("axpy", got, func(i int) float64 { return C(i) + A(i)*0.7 })
		s, acc := slices.Clone(a), slices.Clone(c)
		stateRow(s, b, acc, 0.9, 0.3, -1.2)
		state := func(i int) float64 { return 0.9*A(i) + 0.3*B(i) }
		check("stateRow's state", s, state)
		check("stateRow's sum", acc, func(i int) float64 { return C(i) - 1.2*state(i) })

		got = slices.Clone(a)
		silu(got)
		check("silu", got, func(i int) float64 { return A(i) / (1 + math.Exp(-A(i))) })
		got = slices.Clone(a)
		got[0] = -200
		var sum float64
		for i := 1; i < n; i++ {
			sum += math.Exp(A(i))
		}
		softmax(got)
		check("softmax", got[1:], func(i int) float64 { return math.Exp(A(i+1)) / sum })

		x := vec{f: b}
		m, bf := mat{rows: 1, cols: n, f: a}, mat{rows: 1, cols: n}
		var want, wantBF float64
		for i := range a {
			bf.bf = append(bf.bf, toBF16(a[i])...)
			want += A(i) * B(i)
			wantBF += float64(bf16(bf.bf[2*i:])) * B(i)
		}
		got = make([]float32, 1)
		m.mul(&x, got)
		check("dot", got, func(int) float64 { return want })
		bf.mul(&x, got)
		check("bf16 dot", got, func(int) float64 { return wantBF })
	}
}

func TestSumRows(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	var sum [32]float32
	var want [32]float64
	rows, k := make([]float32, 5*32), make([]float32, 5)
	for i := range sum {
		sum[i] = r.Float32()
		want[i] = float64(sum[i])
	}
	for i := range k {
		k[i] = r.Float32()
		for j := range want {
			rows[i*32+j] = r.Float32()
			want[j] += float64(k[i]) * float64(rows[i*32+j])
		}
	}
	sumRows32(&sum, &rows[0], &k[0], len(k))
	for i := range sum {
		if math.Abs(float64(sum[i])-want[i]) > 1e-6*want[i] {
			t.Errorf("%d: %v, want %v", i, sum[i], want[i])
		}
	}
}

func TestQuantize(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	v := newVec(32*3 + 7) // the third group is left at zero
	for i := range v.f {
		if i/32 != 2 {
			v.f[i] = float32(r.NormFloat64())
		}
	}
	v.quantize()
	for g := range v.s {
		var big, sum float64
		part := v.f[g*32 : min(g*32+32, len(v.f))]
		for _, x := range part {
			big = max(big, math.Abs(float64(x)))
		}
		for i := range 32 {
			var want float64
			if i < len(part) && big > 0 {
				want = float64(part[i]) * 127 / big
			}
			if math.Abs(float64(v.q[g*32+i])-want) > 0.5001 {
				t.Errorf("group %d, code %d: %d, want %v", g, i, v.q[g*32+i], want)
			}
			sum += float64(v.q[g*32+i])
		}
		if float64(v.fix[g]) != 8*sum || math.Abs(float64(v.s[g])-big/127) > 1e-8 {
			t.Errorf("group %d: scale %v and fix %d, want %v and %v", g, v.s[g], v.fix[g], big/127, 8*sum)
		}
	}
}

// TestMulAll checks that several matrices of different widths, cut in pieces, give each row once.
func TestMulAll(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	var ps []prod
	for _, size := range [][2]int{{700, 130}, {3, 48}, {1, 9}, {900, 77}} {
		m := &mat{rows: size[0], cols: size[1], f: make([]float32, size[0]*size[1])}
		x := newVec(m.cols)
		for i := range m.f {
			m.f[i] = r.Float32()
		}
		for i := range x.f {
			x.f[i] = r.Float32()
		}
		ps = append(ps, prod{m, x, make([]float32, m.rows)})
	}
	mulAll(ps...)
	for _, p := range ps {
		want := make([]float32, p.m.rows)
		p.m.mulRows(0, p.x, want)
		if !slices.Equal(p.y, want) {
			t.Errorf("%dx%d: rows differ", p.m.rows, p.m.cols)
		}
	}
}

// f4Matrix makes a random matrix in Meta's int4 form.
func f4Matrix(rows, cols int) mat {
	r := rand.New(rand.NewPCG(1, 2))
	m := mat{rows: rows, cols: cols}
	for range rows * cols / 2 {
		m.f4 = append(m.f4, byte(r.Uint32()))
	}
	for range rows * cols / f4Group {
		m.scales = binary.LittleEndian.AppendUint16(m.scales, uint16(0x1000+r.IntN(0x800)))
		m.offsets = binary.LittleEndian.AppendUint16(m.offsets, uint16(0xc400+r.IntN(0x800)))
	}
	return m
}

func TestF4Row(t *testing.T) {
	m := f4Matrix(3, 2*f4Group)
	got := make([]float32, m.cols)
	for i := range m.rows {
		m.f4Row(i, got)
		for j, v := range got {
			at := i*m.cols + j
			scale, offset := fromF16(binary.LittleEndian.Uint16(m.scales[at/f4Group*2:])), fromF16(binary.LittleEndian.Uint16(m.offsets[at/f4Group*2:]))
			code := m.f4[at/2] >> (at % 2 * 4) & 15
			if want := bf16(toBF16((float32(code) + offset) * scale)); v != want {
				t.Fatalf("row %d, column %d: %v, want %v", i, j, v, want)
			}
		}
	}
}

func BenchmarkMulF4(b *testing.B) {
	m := f4Matrix(6656, 19968)
	x, y := newVec(m.cols), make([]float32, m.rows)
	for i := range x.f {
		x.f[i] = float32(i%7) - 3
	}
	b.SetBytes(int64(len(m.f4)))
	for b.Loop() {
		m.mul(x, y)
	}
}
