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
	"testing"
)

// TestLockProducts: many products at once are those one by one.
func TestLockProducts(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	some := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		return x
	}
	for _, in := range []int{3, 8, 9, 18, 64, 131} {
		for _, out := range []int{1, 3, 4, 7, 32} {
			for count := 1; count < 8; count++ {
				m := lockMat{in, out, some(in * out), some(out)}
				x, got, want := some(count*(in+2)), make([]float32, count*(out+1)), make([]float32, out)
				m.mulAll(got, out+1, x, in+2, count)
				for j := range count {
					m.mul(want, x[j*(in+2):])
					for i := range want {
						if math.Abs(float64(got[j*(out+1)+i]-want[i])) > 1e-4 {
							t.Fatalf("%d by %d, %d of %d: %v, want %v", out, in, j, count, got[j*(out+1)+i], want[i])
						}
					}
					if got[j*(out+1)+out] != 0 {
						t.Fatalf("%d by %d, %d of %d: it wrote past a row", out, in, j, count)
					}
				}
			}
		}
	}
}

// smallLock writes a voice lock with weights by chance, and loads it.
func smallLock(t *testing.T) *voiceLock {
	const n, hidden, wide, small = 16, 8, 16, 4
	r := rand.New(rand.NewPCG(3, 4))
	head, data := map[string]any{}, []byte{}
	put := func(name string, by float64, shape ...int) {
		from := len(data)
		size := 1
		for _, d := range shape {
			size *= d
		}
		for range size {
			x := r.NormFloat64() * by
			if by == 0 {
				x = 1
			}
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(float32(x)))
		}
		head[name] = map[string]any{"dtype": "F32", "shape": shape, "data_offsets": []int{from, len(data)}}
	}
	mat := func(name string, in, out int, more ...int) {
		put(name+".weight", 1/math.Sqrt(float64(in)), append([]int{out, in}, more...)...)
		put(name+".bias", 0.1, out)
	}
	norm := func(name string, n int) { put(name+".weight", 0, n); put(name+".bias", 0.1, n) }
	batch := func(name string, n int) {
		norm(name, n)
		put(name+".running_mean", 0.1, n)
		put(name+".running_var", 0, n)
	}
	for i, bins := range lockBands {
		at := strconv.Itoa(i) + "."
		norm("sep_model.subband_norm.BN."+at+"0", 3*bins)
		mat("sep_model.subband_norm.BN."+at+"1", 3*bins, n, 1)
		norm("sep_model.band_masker.mask."+at+"0", n)
		mat("sep_model.band_masker.mask."+at+"1", n, 4*n, 1)
		mat("sep_model.band_masker.mask."+at+"3", 4*n, 4*n, 1)
		mat("sep_model.band_masker.mask."+at+"5", 4*n, 4*bins, 1)
		mat("spk_ft.context.attenFuse.Linear."+strconv.Itoa(i), wide, n)
	}
	for i := range 2 {
		name := "sep_model.separator.separation." + strconv.Itoa(i) + "."
		norm(name+"band_rnn.norm", n)
		norm(name+"band_comm.norm", n)
		mat(name+"band_rnn.proj", hidden, n)
		mat(name+"band_comm.proj", 2*hidden, n)
		for _, m := range []string{"band_rnn.rnn.%s_l0", "band_comm.rnn.%s_l0", "band_comm.rnn.%s_l0_reverse"} {
			put(name+fmt.Sprintf(m, "weight_ih"), 0.3, 4*hidden, n)
			put(name+fmt.Sprintf(m, "weight_hh"), 0.3, 4*hidden, hidden)
			put(name+fmt.Sprintf(m, "bias_ih"), 0.1, 4*hidden)
			put(name+fmt.Sprintf(m, "bias_hh"), 0.1, 4*hidden)
		}
	}
	put("spk_ft.context.attenFuse.multihead_attn.in_proj_weight", 0.2, 3*n, n)
	put("spk_ft.context.attenFuse.multihead_attn.in_proj_bias", 0.1, 3*n)
	mat("spk_ft.context.attenFuse.multihead_attn.out_proj", n, n)
	mat("spk_ft.context.fusionLayer.fc.linear", n, n)
	const model = "spk_ft.context.encoder.spk_model."
	mat(model+"layer1.conv", lockMels, wide, 5)
	batch(model+"layer1.bn", wide)
	for i := 2; i < 5; i++ {
		name := model + "layer" + strconv.Itoa(i) + ".se_res2block."
		for _, at := range []string{"0.", "2."} {
			mat(name+at+"conv", wide, wide, 1)
			batch(name+at+"bn", wide)
		}
		for j := range lockParts - 1 {
			mat(name+"1.convs."+strconv.Itoa(j), wide/lockParts, wide/lockParts, 3)
			batch(name+"1.bns."+strconv.Itoa(j), wide/lockParts)
		}
		mat(name+"3.linear1", wide, small)
		mat(name+"3.linear2", small, wide)
	}
	text, err := json.Marshal(head)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	file := append(append(binary.LittleEndian.AppendUint64(nil, uint64(len(text))), text...), data...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), file, 0o600); err != nil {
		t.Fatal(err)
	}
	v, err := loadVoiceLock(dir)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// murmur is a made-up sound that changes all the time.
func murmur(n int, seed uint64) []float32 {
	r := rand.New(rand.NewPCG(seed, 0))
	x := make([]float32, n)
	for i := range x {
		at := float64(i) / soundRate
		x[i] = float32(0.2*math.Sin(2*math.Pi*(180+40*math.Sin(3*at))*at)*(1+math.Sin(9*at)) + 0.01*r.NormFloat64())
	}
	return x
}

// TestVoiceLock: it doesn't matter in what pieces a sound comes. That the weights do what the original does with them is for
// TestVoiceLockReal.
func TestVoiceLock(t *testing.T) {
	v := smallLock(t)
	if _, err := v.learn(murmur(lockSample-1, 1)); err == nil {
		t.Error("it learnt a voice from less than three seconds")
	}
	voice, err := v.learn(murmur(4*soundRate, 1))
	if err != nil {
		t.Fatal(err)
	}
	x := murmur(soundRate, 2)
	whole := v.stream(voice).add(x)
	if late := len(x) - len(whole); late < 0 || late > 400 {
		t.Errorf("%d samples behind", late)
	}
	for _, size := range []int{100, 1600, 7001} {
		s, got := v.stream(voice), []float32{}
		for at := 0; at < len(x); at += size {
			got = append(got, s.add(x[at:min(at+size, len(x))])...)
		}
		if len(got) != len(whole) {
			t.Fatalf("in pieces of %d it gives %d samples, and %d at once", size, len(got), len(whole))
		}
		for i := range got {
			if math.Abs(float64(got[i]-whole[i])) > 1e-4 {
				t.Fatalf("in pieces of %d, sample %d is %v, and %v at once", size, i, got[i], whole[i])
			}
		}
	}
	if v, err := loadVoiceLock(t.TempDir()); v != nil || err != nil {
		t.Errorf("an empty folder has the lock %v, %v", v, err)
	}
}

// TestGate: it opens for the voice, not for what is left of others, and keeps the beginning of a word.
func TestGate(t *testing.T) {
	o := &onlyVoice{}
	piece := func(level float32) []float32 { return slices.Repeat([]float32{level}, gatePiece) }
	var sounds, turns string
	for _, x := range []struct {
		n          int
		came, left float32
	}{
		{5, 0.0001, 0.0001}, // an empty room
		{5, 0.1, 0.1},       // the voice
		{12, 0.0001, 0.0001},
		{10, 0.1, 0.01},    // somebody else, as loud
		{10, 0.02, 0.0195}, // somebody quiet, whom the lock takes for the voice
		{5, 0.14, 0.06},    // the voice, among others
		{12, 0.1, 0.01},    // and the others
	} {
		for range x.n {
			h := o.judge(piece(x.came), piece(x.left))
			sounds += string(".#"[btoi(h.sound[0] != 0)])
			if h.began || h.ended {
				turns += fmt.Sprintf("%v at %d ms, ", h.began, h.ms)
			}
		}
	}
	const want = "....." + "#############" + "........................" + "#############" + "...." // open from the piece that is heard first, and 8 more
	if sounds != want {
		t.Errorf("it lets through\n%s, want\n%s", sounds, want)
	}
	if want := "true at 500 ms, false at 1800 ms, true at 4200 ms, false at 5500 ms, "; turns != want {
		t.Errorf("the voice is there: %swant %s", turns, want)
	}
}

// TestGateAgain checks that the voice may go on softly after a pause, and that nobody else may, nor the voice much later.
func TestGateAgain(t *testing.T) {
	for _, x := range []struct {
		name       string
		pause      int
		came, left float32
		want       bool
	}{
		{"the voice, after a second", 10, 0.035, 0.035, true},
		{"the voice, much later", 40, 0.035, 0.035, false},
		{"what is left of somebody else", 10, 0.06, 0.035, false},
		{"somebody quieter", 10, 0.02, 0.02, false},
	} {
		o, opened := &onlyVoice{}, false
		add := func(n int, came, left float32) {
			for range n {
				h := o.judge(slices.Repeat([]float32{came}, gatePiece), slices.Repeat([]float32{left}, gatePiece))
				opened = opened || h.began
			}
		}
		add(30, 0.1, 0.1)
		add(x.pause, 0.0001, 0.0001)
		opened = false
		add(2, x.came, x.left)
		if opened != x.want {
			t.Errorf("%s: it opens: %v, want %v", x.name, opened, x.want)
		}
	}
}

// TestLowCut checks that a constant goes away, whenever it begins, and that a voice stays as it is.
func TestLowCut(t *testing.T) {
	c := &lowCut{}
	level := func(offset, voice float64, n int) float64 {
		x := make([]float32, n*gatePiece)
		for i := range x {
			x[i] = float32(offset + voice*math.Sin(2*math.Pi*120*float64(i)/soundRate))
		}
		x = c.add(x)[(n-1)*gatePiece:]
		return math.Sqrt(float64(dot(x, x)) / gatePiece)
	}
	if got := level(0.1, 0, 1); got > 1e-6 {
		t.Errorf("a constant from the start leaves %v", got)
	}
	if got := level(0.03, 0, 5); got > 1e-4 {
		t.Errorf("another constant leaves %v", got)
	}
	if got, want := level(0.03, 0.1, 5), 0.1/math.Sqrt2; math.Abs(got-want) > 0.01*want {
		t.Errorf("a voice at 120 Hz has %v, want %v", got, want)
	}
}

// TestUsual checks that a soft first piece doesn't stand for the voice.
func TestUsual(t *testing.T) {
	o := &onlyVoice{}
	for i := range 15 {
		x := slices.Repeat([]float32{[]float32{0.1, 0.005}[btoi(i == 0)]}, gatePiece)
		o.judge(x, x)
	}
	if o.usual < 0.08 {
		t.Errorf("its usual loudness is %v, want about 0.1", o.usual)
	}
}
