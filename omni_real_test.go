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

// TestOmniReal runs a real MiniCPM-o checkpoint on the CPU, and writes the tokens and the logits of every one, for
// tools/omni_check.py. GOIN_TEST_OMNI is the checkpoint, GOIN_TEST_OMNI_CHATS a list of requests with a max, and GOIN_TEST_OMNI_OUT
// where the files go.
func TestOmniReal(t *testing.T) {
	dir, out := os.Getenv("GOIN_TEST_OMNI"), os.Getenv("GOIN_TEST_OMNI_OUT")
	if dir == "" {
		t.Skip("GOIN_TEST_OMNI names no checkpoint")
	}
	var chats []struct {
		chat
		Max int `json:"max"`
	}
	if err := json.Unmarshal([]byte(os.Getenv("GOIN_TEST_OMNI_CHATS")), &chats); err != nil {
		t.Fatal(err)
	}
	k := mustOmniTokenizer(t, dir)
	f := omniFormat(k)
	for i := range chats {
		c := &chats[i]
		m, err := load(dir)
		if err != nil {
			t.Fatal(err)
		}
		ids, _, err := f.prompt(&c.chat)
		if err != nil {
			t.Fatal(err)
		}
		file, err := os.Create(filepath.Join(out, fmt.Sprintf("chat%d.f32", i)))
		if err != nil {
			t.Fatal(err)
		}
		w := bufio.NewWriter(file)
		var logits []float32
		step := func(id int) {
			if logits, err = m.step(id, true); err == nil {
				err = binary.Write(w, binary.LittleEndian, logits)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		at, prompt := time.Now(), len(ids)
		for _, id := range ids {
			step(id)
		}
		r := f.reader(&c.chat, "call")
		for len(ids) < prompt+c.Max && !r.ended() {
			id := argmax(logits)
			ids = append(ids, id)
			r.add(id)
			step(id)
		}
		all, calls := collect(f.reader(&c.chat, "call"), ids[prompt:])
		fmt.Printf("chat %d: read %d and made %d in %v, ended by itself: %v\nreasoning: %q\ncontent: %q\n",
			i, prompt, len(ids)-prompt, time.Since(at).Round(time.Second), r.ended(), all.reasoning, all.content)
		for _, call := range calls {
			fmt.Printf("call: %s %s\n", call.Function.Name, call.Function.Arguments)
		}
		b, _ := json.Marshal(map[string]any{"ids": ids, "prompt": prompt})
		if err := os.WriteFile(filepath.Join(out, fmt.Sprintf("chat%d.json", i)), b, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := w.Flush(); err != nil {
			t.Fatal(err)
		}
		if err := file.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
