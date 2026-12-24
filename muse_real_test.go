package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestMuseReal has the real model answer the chats of GOIN_TEST_MUSE_CHATS, a JSON list, each with a "max" of tokens to make.
// GOIN_TEST_MUSE names the checkpoint. What went in and came out, and all logits, go to GOIN_TEST_MUSE_OUT, for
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
	for i := range chats {
		c := &chats[i]
		at := time.Now()
		m, err := loadMuse(dir)
		if err != nil {
			t.Fatal(err)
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
			if logits, err = m.step(id, true); err == nil {
				err = binary.Write(w, binary.LittleEndian, logits)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		fmt.Printf("chat %d: loaded in %v, %d tokens to read\n", i, time.Since(at).Round(time.Millisecond), len(ids))
		at = time.Now()
		prompt := len(ids)
		for _, id := range ids {
			step(id)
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
