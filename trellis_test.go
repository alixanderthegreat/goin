package main

import (
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"testing"
)

// trellisAnswers is what Basalt's reference makes of the matrix of 128x256 that madeTrellis gives for each rate: stq_dequant_inner's
// weights, as the FNV-1a of their f32, and rows 0, 1, 63 and 127 of stq_dense_ref_f64.
var trellisAnswers = []struct {
	rate    int
	weights uint64
	y       [4]float32
}{
	{24, 0x5fa21f57a85b749d, [4]float32{-32.989254, 89.2042389, 8.82837105, -28.9093246}},
	{26, 0x110a151d784ab25a, [4]float32{-36.1050491, -52.9929924, -3.71063232, 6.36456871}},
	{28, 0xca2404d625e672a5, [4]float32{12.1134577, 7.64909124, -5.30713797, -7.0081811}},
	{30, 0x4833c0115615793e, [4]float32{-13.1700516, 12.9788914, 43.129261, -26.6940956}},
	{32, 0x3efe5be66d2b755c, [4]float32{41.656868, -27.8350677, -19.0670261, -7.16206837}},
	{34, 0x3ed46d6075da090c, [4]float32{-31.9639893, -35.2872543, 12.1331177, 1.46974921}},
	{36, 0xda316715b7b27e5c, [4]float32{43.1351166, 55.4563599, -25.2617912, 94.5059128}},
	{38, 0x5c4c9755e9af0afb, [4]float32{42.82024, -41.2871361, 3.08160782, -30.1568756}},
	{40, 0xade2790134b4c56b, [4]float32{82.614975, -72.5068054, 63.0639839, 29.8419228}},
	{42, 0xaa62d3a96a46593e, [4]float32{19.9629078, 59.0543823, -42.8201523, -3.71809483}},
	{44, 0xf873efb0c796ca7a, [4]float32{108.166191, 41.8931694, 92.3684464, 71.9983215}},
	{46, 0xbecb2808b0affb29, [4]float32{46.0551338, -38.3293686, 64.2575226, 11.0203505}},
	{48, 0xc799dfc8743c3e1f, [4]float32{-63.7954483, -35.7953453, -1.8500973, 13.0917616}},
	{50, 0x9cf4d01497214b88, [4]float32{-47.2476845, -81.1309967, 74.9551697, -41.9384003}},
	{52, 0x9f27782a38f84b15, [4]float32{-27.2122192, -3.70221472, 61.4346313, -55.0579567}},
	{54, 0x2107ebf56ea70142, [4]float32{-6.05982256, -71.2259216, 41.4057503, -74.3162766}},
	{56, 0x55555bc1dfa15a4d, [4]float32{2.38839722, -7.07984686, -58.2891273, -4.06751728}},
	{58, 0x9b541149e7af36d4, [4]float32{148.215179, -18.0731525, -74.0714035, -69.4591141}},
	{60, 0x7fa84cc631c6609e, [4]float32{26.0071507, -73.2952652, 47.0508575, -9.25542164}},
	{62, 0x4be3008f2562dfe5, [4]float32{12.1812553, 25.8178215, -9.53187847, 14.9585629}},
	{64, 0x8e86cc00fa637e89, [4]float32{15.6245213, 41.3166542, 95.0717468, -27.8276329}},
}

// madeTrellis gives a matrix of random bits, and an input for it.
func madeTrellis(t testing.TB, rows, cols, rate int) (mat, []float32) {
	t.Helper()
	s := uint64(88172645463325252) + uint64(rate)
	random := func() uint32 {
		s ^= s << 13
		s ^= s >> 7
		s ^= s << 17
		return uint32(s >> 32)
	}
	data := make([]byte, rows*cols/128*rate)
	for i := range data {
		data[i] = byte(random())
	}
	for range rows + cols {
		v := 0x3800 + random()&0x7ff
		data = binary.LittleEndian.AppendUint16(data, uint16(v|random()&1<<15))
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(int(random()%2001)-1000) / 256
	}
	m, err := newTrellis(rows, cols, rate, data)
	if err != nil {
		t.Fatal(err)
	}
	return m, x
}

func TestTrellis(t *testing.T) {
	const rows, cols = 128, 256
	for _, want := range trellisAnswers {
		m, x := madeTrellis(t, rows, cols, want.rate)
		inner := make([]float32, rows*cols)
		var w trellisWeights
		for band := range rows / trellisTile {
			for col := range cols / trellisTile {
				m.t.tile(band, col, cols, &w)
				for i := range w {
					for o, v := range w[i] {
						inner[(band*trellisTile+o)*cols+col*trellisTile+i] = v
					}
				}
			}
		}
		h := fnv.New64a()
		binary.Write(h, binary.LittleEndian, inner)
		if h.Sum64() != want.weights {
			t.Errorf("rate %d: other weights than the reference", want.rate)
		}
		in, y, row := newVec(cols), make([]float32, rows), make([]float32, cols)
		copy(in.f, x)
		m.mul(in, y)
		for k, i := range []int{0, 1, 63, 127} {
			m.row(i, row)
			for _, got := range []float32{y[i], dot(row, x)} {
				if math.Abs(float64(got-want.y[k])) > 1e-3 {
					t.Errorf("rate %d: row %d gives %v, the reference %v", want.rate, i, got, want.y[k])
				}
			}
		}
	}
}

// A part gives the same as those rows of the whole.
func TestTrellisPart(t *testing.T) {
	m, x := madeTrellis(t, 512, 384, 46)
	in, all, some := newVec(384), make([]float32, 512), make([]float32, 256)
	copy(in.f, x)
	m.mul(in, all)
	p := m.part(128, 256)
	p.mul(in, some)
	for i, v := range some {
		if v != all[128+i] {
			t.Fatalf("row %d of the part is %v, and of the whole %v", i, v, all[128+i])
		}
	}
	for _, bad := range [][3]int{{128, 128, 45}, {128, 128, 66}, {64, 128, 48}, {128, 200, 48}} {
		if _, err := newTrellis(bad[0], bad[1], bad[2], nil); err == nil {
			t.Errorf("a trellis of %v is no error", bad)
		}
	}
}

// realMuse loads a checkpoint, with the layers of the pack that GOIN_TEST_TRELLIS names, if it does.
func realMuse(t *testing.T, dir string) *muse {
	t.Helper()
	m := mustLoadMuse(t, dir)
	if pack := os.Getenv("GOIN_TEST_TRELLIS"); pack != "" {
		if err := m.takeTrellis(pack); err != nil {
			t.Fatal(err)
		}
	}
	return m
}

// TestTrellisReal compares some rows of a real pack with Meta's int4 of the same model.
func TestTrellisReal(t *testing.T) {
	dir := os.Getenv("GOIN_TEST_MUSE")
	if dir == "" || os.Getenv("GOIN_TEST_TRELLIS") == "" {
		t.Skip("GOIN_TEST_MUSE and GOIN_TEST_TRELLIS aren't set")
	}
	a, b := mustLoadMuse(t, dir), realMuse(t, dir)
	for _, i := range []int{0, len(a.layers) / 2, len(a.layers) - 1} {
		x, y := &a.layers[i], &b.layers[i]
		for _, p := range []struct {
			name string
			a, b *mat
		}{{"q", &x.q, &y.q}, {"gate", &x.gate, &y.gate}, {"k", &x.k, &y.k}, {"v", &x.v, &y.v}, {"o", &x.o, &y.o},
			{"open", &x.open, &y.open}, {"up", &x.up, &y.up}, {"down", &x.down, &y.down}} {
			for _, row := range []int{0, p.a.rows - 1} {
				u, v := make([]float32, p.a.cols), make([]float32, p.a.cols)
				p.a.row(row, u)
				p.b.row(row, v)
				like := dot(u, v) / float32(math.Sqrt(float64(dot(u, u))*float64(dot(v, v))))
				fmt.Printf("layer %d %s row %d: rate %d, cosine %.4f\n", i, p.name, row, p.b.t.rate, like)
				if like < 0.9 {
					t.Errorf("layer %d %s row %d is another weight", i, p.name, row)
				}
			}
		}
	}
}

// TestTrellisMost holds the largest weights, which the cards scale by, to what the windows really stand for.
func TestTrellisMost(t *testing.T) {
	for i := range trellisCodes {
		c := &trellisCodes[i]
		var most float32
		for _, p := range c.windows() {
			most = max(most, p[0], -p[0], p[1], -p[1])
		}
		if most != c.most {
			t.Errorf("rate %d: %v, not %v", trellisLeast+2*i, most, c.most)
		}
	}
}

// TestTrellisRounds expects the rounding of the cards to cost about 1% of a product at every rate.
func TestTrellisRounds(t *testing.T) {
	for rate := trellisLeast; rate <= trellisMost; rate += 2 {
		m, x := madeTrellis(t, 256, 1024, rate)
		v, want, got := newVec(1024), make([]float32, 256), make([]float32, 256)
		copy(v.f, x)
		m.mul(v, want)
		m.t.rounds = true
		m.mul(v, got)
		if d := apart(got, want); !(d > 0.002 && d < 0.02) {
			t.Errorf("rate %d: %.3g of its size away", rate, d)
		}
	}
}
