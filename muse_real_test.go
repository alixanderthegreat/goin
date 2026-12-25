package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// TestMuseReal has the real model answer the chats of GOIN_TEST_MUSE_CHATS, a JSON list, each with a "max" of tokens to make.
// GOIN_TEST_MUSE names the checkpoint, and GOIN_TEST_MUSE_SPLIT the layers for each card, as in 26,26, if not for the CPU. What went in and came out, and all logits, go to GOIN_TEST_MUSE_OUT, for
// tools/muse_check.py to compare with the reference.
func TestMuseReal(t *testing.T) {
	dir, out := os.Getenv("GOIN_TEST_MUSE"), os.Getenv("GOIN_TEST_MUSE_OUT")
	if dir == "" {
		t.Skip("GOIN_TEST_MUSE names no checkpoint")
	}
	var chats []struct {
		chat
		Max int `json:"max"`
	}
	if err := json.Unmarshal([]byte(os.Getenv("GOIN_TEST_MUSE_CHATS")), &chats); err != nil {
		t.Fatal(err)
	}
	k := mustMuseTokenizer(t, dir)
	var cards *museSeq
	if split := os.Getenv("GOIN_TEST_MUSE_SPLIT"); split != "" {
		on, layers, err := parseSplit(split)
		if err != nil {
			t.Fatal(err)
		}
		cards = mustMuseSeq(t, mustLoadMuse(t, dir), on, layers, 4096, 256, false)
	}
	for i := range chats {
		c := &chats[i]
		at := time.Now()
		m, err := loadMuse(dir)
		if err != nil {
			t.Fatal(err)
		}
		next := m.step
		if cards != nil {
			if err := cards.reset(); err != nil {
				t.Fatal(err)
			}
			next = cards.step
		}
		ids, _, err := k.musePrompt(&c.chat, "2026-12-24")
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(out, fmt.Sprintf("chat%d.f32", i)))
		if err != nil {
			t.Fatal(err)
		}
		w := bufio.NewWriter(f)
		var logits []float32
		step := func(id int) {
			if logits, err = next(id, true); err == nil {
				err = binary.Write(w, binary.LittleEndian, logits)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		fmt.Printf("chat %d: loaded in %v, %d tokens to read\n", i, time.Since(at).Round(time.Millisecond), len(ids))
		at = time.Now()
		prompt := len(ids)
		if cards != nil && os.Getenv("GOIN_TEST_MUSE_FAST") != "" { // no logits of the prompt then
			if logits, err = fed(cards.feed(t.Context(), ids, true)); err != nil {
				t.Fatal(err)
			}
		} else {
			for _, id := range ids {
				step(id)
			}
		}
		fmt.Printf("read in %v\n", time.Since(at).Round(time.Millisecond))
		at = time.Now()
		r := k.newMuseReply(&c.chat)
		var all delta
		take := func(d delta) {
			all.reasoning += d.reasoning
			all.content += d.content
			if d.call != nil {
				fmt.Printf("call: %s %s\n", d.call.Function.Name, d.call.Function.Arguments)
			}
		}
		for len(ids) < prompt+c.Max && !r.done {
			id := argmax(logits)
			ids = append(ids, id)
			take(r.add(id))
			step(id)
		}
		if !r.done {
			take(r.end())
		}
		made := len(ids) - prompt
		fmt.Printf("made %d in %v, ended by itself: %v\nreasoning: %s\ncontent: %s\nraw: ", made, time.Since(at).Round(time.Millisecond), r.done, all.reasoning, all.content)
		for _, id := range ids[prompt:] {
			if name, ok := k.names[id]; ok {
				fmt.Print(name)
			} else {
				fmt.Print(k.piece(id))
			}
		}
		fmt.Println()
		b, _ := json.Marshal(map[string]any{"ids": ids, "prompt": prompt})
		if err := os.WriteFile(filepath.Join(out, fmt.Sprintf("chat%d.json", i)), b, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := w.Flush(); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// TestMuseTowerReal holds the real tower on a card to the reference. GOIN_TEST_MUSE_VISION is what tools/muse_vision_check.py wrote.
func TestMuseTowerReal(t *testing.T) {
	path := os.Getenv("GOIN_TEST_MUSE_VISION")
	dir := os.Getenv("GOIN_TEST_MUSE")
	if path == "" || dir == "" {
		t.Skip("GOIN_TEST_MUSE and GOIN_TEST_MUSE_VISION aren't set")
	}
	index := card(t)
	text, err := readMuseConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	v, err := loadMuseVision(dir, text)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	d := must(cuda.Open(index))(t)
	defer d.Close()
	var tower *museTower
	if err := d.Do(func() error {
		s, err := d.NewStream()
		if err == nil {
			tower, err = newMuseTower(d, s, v, museEyes(1<<21).patches())
		}
		return err
	}); err != nil {
		t.Fatal(err)
	}
	for _, p := range []*picture{museLens.frames(paint(12*28, 20*28), nil, 12, 20), museFilm.frames(paint(5*56, 7*56), paintFrame(5*56, 7*56, 1), 5, 7)} {
		start := time.Now()
		if err := tower.see(p, d.Do); err != nil {
			t.Fatal(err)
		}
		took := time.Since(start)
		least, sum := 1.0, 0.0
		for i := range p.rows * p.cols {
			var ab, aa, bb float64
			for j := range text.Hidden {
				a, b := float64(p.vectors[i*text.Hidden+j]), float64(math.Float32frombits(binary.LittleEndian.Uint32(data[4*j:])))
				ab, aa, bb = ab+a*b, aa+a*a, bb+b*b
			}
			data = data[4*text.Hidden:]
			c := ab / math.Sqrt(aa*bb)
			least, sum = min(least, c), sum+c
		}
		t.Logf("%d tokens of %d patches in %v: cosine with the reference %.6f on average, %.6f at least", p.rows*p.cols, p.patches(), took.Round(time.Millisecond), sum/float64(p.rows*p.cols), least)
		if least < 0.99 {
			t.Errorf("a vector differs: cosine %v", least)
		}
	}
	big := museLens.frames(make([]uint8, 3*48*55*28*28), nil, 48, 55)
	start := time.Now()
	if err := tower.see(big, d.Do); err != nil {
		t.Fatal(err)
	}
	t.Logf("%d tokens, the most by default, in %v", 48*55, time.Since(start).Round(time.Millisecond))
}
