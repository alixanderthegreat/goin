package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// readRef gives the arrays of a reference of Basalt's quality suite (docs/precision/quality-suite.md there), a safetensors file.
func readRef(t *testing.T, path string) map[string][]byte {
	t.Helper()
	file := must(os.ReadFile(path))(t)
	n := binary.LittleEndian.Uint64(file)
	var head map[string]json.RawMessage
	if err := json.Unmarshal(file[8:8+n], &head); err != nil {
		t.Fatal(err)
	}
	all := map[string][]byte{}
	for name, raw := range head {
		var at struct {
			Dtype string `json:"dtype"`
			Range [2]int `json:"data_offsets"`
		}
		if name == "__metadata__" {
			continue
		}
		if err := json.Unmarshal(raw, &at); err != nil {
			t.Fatal(err)
		}
		all[name], all[name+" dtype"] = file[8+n:][at.Range[0]:at.Range[1]], []byte(at.Dtype)
	}
	return all
}

// numbers reads an array of whole numbers.
func numbers(t *testing.T, all map[string][]byte, name string) []int {
	t.Helper()
	b := all[name]
	var x []int
	switch kind := string(all[name+" dtype"]); kind {
	case "U8":
		for _, v := range b {
			x = append(x, int(v))
		}
	case "I32":
		for i := 0; i < len(b); i += 4 {
			x = append(x, int(int32(binary.LittleEndian.Uint32(b[i:]))))
		}
	case "I64":
		for i := 0; i < len(b); i += 8 {
			x = append(x, int(binary.LittleEndian.Uint64(b[i:])))
		}
	default:
		t.Fatalf("%s is %q", name, kind)
	}
	return x
}

// TestMuseQuality has the real model on the cards read the conversations of GOIN_TEST_MUSE_REF, a reference that the unquantized
// model made, and writes to GOIN_TEST_MUSE_OUT what goin gives the same tokens, as score.py of Basalt's quality suite reads it:
// for each place the logarithms of their chances, what is left for all others, and the likeliest token.
// GOIN_TEST_MUSE names the checkpoint, GOIN_TEST_TRELLIS a pack for its layers, GOIN_TEST_MUSE_SPLIT the layers for each card, GOIN_TEST_MUSE_MOST how many
// conversations to read, GOIN_TEST_MUSE_EVERY 20 for the suite's smoke test, every 20th that is shorter than 5000 tokens, and GOIN_TEST_MUSE_EXACT leaves the inputs unrounded.
func TestMuseQuality(t *testing.T) {
	dir, path, out := os.Getenv("GOIN_TEST_MUSE"), os.Getenv("GOIN_TEST_MUSE_REF"), os.Getenv("GOIN_TEST_MUSE_OUT")
	if dir == "" || path == "" {
		t.Skip("GOIN_TEST_MUSE and GOIN_TEST_MUSE_REF aren't set")
	}
	ref := readRef(t, path)
	tokens, talks, rows, ids := numbers(t, ref, "tokens"), numbers(t, ref, "conv_off"), numbers(t, ref, "row_off"), numbers(t, ref, "topk_ids")
	if most := os.Getenv("GOIN_TEST_MUSE_MOST"); most != "" {
		var n int
		fmt.Sscan(most, &n)
		talks = talks[:min(n+1, len(talks))]
	}
	every, size := 1, 0
	if text := os.Getenv("GOIN_TEST_MUSE_EVERY"); text != "" {
		fmt.Sscan(text, &every)
	}
	read := func(c int) bool { return every == 1 || c%every == 0 && talks[c+1]-talks[c] < 5000 }
	for c := range talks[1:] {
		if read(c) {
			size = max(size, talks[c+1]-talks[c])
		}
	}
	on, layers, err := parseSplit(os.Getenv("GOIN_TEST_MUSE_SPLIT"))
	if err != nil {
		t.Fatal(err)
	}
	const batch = museRows
	a := mustMuseCards(t, realMuse(t, dir), on, layers, size, size, batch, os.Getenv("GOIN_TEST_MUSE_EXACT") != "")
	a.checked(batch)
	q := must(a.open())(t)
	q.placeAll()
	last, vocab := q.parts[len(q.parts)-1], q.parts[0].m.c.Vocab
	logits := make([]float32, batch*vocab)
	f := must(os.Create(out))(t)
	w := bufio.NewWriterSize(f, 1<<20)
	start, scored := time.Now(), 0
	for c := range talks[1:] {
		if !read(c) {
			continue
		}
		if err := q.reset(); err != nil {
			t.Fatal(err)
		}
		for at, end := talks[c], talks[c+1]; at < end; {
			n := must(q.check(fork{ids: tokens[at:min(at+batch, end)]}))(t)
			if rows[at] == rows[at+n] { // nothing to score
				at += n
				continue
			}
			if err := last.d.Do(func() error { return cuda.Download(logits[:n*vocab], q.rowsAfter) }); err != nil {
				t.Fatal(err)
			}
			lines := make([][]byte, n)
			par(n, func(i int) {
				if want := ids[rows[at+i]:rows[at+i+1]]; len(want) > 0 {
					lines[i] = chances(logits[i*vocab:][:vocab], want)
				}
			})
			for _, b := range lines {
				scored += btoi(b != nil)
				if _, err := w.Write(b); err != nil {
					t.Fatal(err)
				}
			}
			at += n
		}
		if c%50 == 0 {
			fmt.Printf("conversation %d of %d after %v, %d places\n", c, len(talks)-1, time.Since(start).Round(time.Second), scored)
		}
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	fmt.Printf("%d places of %d conversations in %v\n", scored, len(talks)-1, time.Since(start).Round(time.Second))
}

// chances is one place's line: the logarithms of the chances of ids as f32, the chance of all other tokens, and the likeliest token.
func chances(logits []float32, ids []int) []byte {
	top := float64(slices.Max(logits))
	sum := 0.0
	for _, v := range logits {
		if d := float64(v) - top; d > -45 {
			sum += math.Exp(d)
		}
	}
	all, left := top+math.Log(sum), 1.0
	b := make([]byte, 0, 4*len(ids)+8)
	for _, id := range ids {
		p := float64(logits[id]) - all
		left -= math.Exp(p)
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(float32(p)))
	}
	b = binary.LittleEndian.AppendUint32(b, math.Float32bits(float32(max(0, left))))
	return binary.LittleEndian.AppendUint32(b, uint32(argmax(logits)))
}

func TestChances(t *testing.T) {
	b := chances([]float32{0, float32(math.Log(3)), 0}, []int{1, 0})
	if len(b) != 16 {
		t.Fatalf("%d bytes", len(b))
	}
	at := func(i int) float64 { return float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))) }
	for i, want := range []float64{math.Log(0.6), math.Log(0.2), 0.2} {
		if math.Abs(at(i)-want) > 1e-6 {
			t.Errorf("%d: %v, want %v", i, at(i), want)
		}
	}
	if top := binary.LittleEndian.Uint32(b[12:]); top != 1 {
		t.Errorf("the likeliest is %d", top)
	}
}
