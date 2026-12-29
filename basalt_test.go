package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writePack writes a .basalt file with one section for the tensors and one for meta.
func writePack(t *testing.T, meta map[string]any, body []byte) string {
	t.Helper()
	text := must(json.Marshal(meta))(t)
	head := make([]byte, 64<<10)
	copy(head, "BASALTMF")
	binary.LittleEndian.PutUint32(head[8:], 2)
	binary.LittleEndian.PutUint32(head[12:], 2)
	binary.LittleEndian.PutUint64(head[16:], uint64(len(head)+len(body)+len(text)))
	at := len(head)
	for i, s := range []struct {
		name string
		data []byte
	}{{"gguf", body}, {"meta", text}} {
		e := head[64+128*i:]
		copy(e, s.name)
		binary.LittleEndian.PutUint64(e[64:], uint64(at))
		binary.LittleEndian.PutUint64(e[72:], uint64(len(s.data)))
		at += len(s.data)
	}
	path := filepath.Join(t.TempDir(), "a.basalt")
	if err := os.WriteFile(path, bytes.Join([][]byte{head, body, text}, nil), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestTakeTrellis(t *testing.T) {
	const hidden, inner, heads, shared = 128, 256, 128, 128
	c := &museConfig{Hidden: hidden, Inner: inner, Layers: 1, Heads: 4, KVHeads: 4, HeadDim: 32}
	tensors, body := map[string]any{}, []byte(nil)
	add := func(name string, kind int, data []byte, shape ...int) {
		tensors[name] = map[string]any{"type_id": kind, "shape": shape, "offset": len(body), "bytes": len(data)}
		body = append(body, data...)
	}
	made := map[string]mat{}
	for i, w := range []struct {
		name       string
		rows, cols int
	}{{"attn_qgkv", 2 * (heads + shared), hidden}, {"attn_output", hidden, heads}, {"ffn_gate", inner, hidden},
		{"ffn_up", inner, hidden}, {"ffn_down", hidden, inner}} {
		rate := 48 + 2*i
		m, _ := madeTrellis(t, w.rows, w.cols, rate)
		made[w.name] = m
		add("blk.0."+w.name+".weight", packTrellis+(rate-trellisLeast)/2, bytes.Join([][]byte{m.t.codes, m.t.in, m.t.out}, nil), w.cols, w.rows)
	}
	for i, name := range []string{"blk.0.attn_norm", "blk.0.post_attention_norm", "blk.0.ffn_norm", "blk.0.post_ffw_norm", "output_norm"} {
		add(name+".weight", packBF16, bytes.Repeat(toBF16(float32(i)), hidden), hidden)
	}
	meta := map[string]any{"arch": "museglimmer", "tensors": tensors, "stq": map[string]any{"codebook": "pair1-w16-v1", "tile_order": "pair_major"}}
	m := &muse{c: c, layers: make([]museLayer, 1)}
	if err := m.takeTrellis(writePack(t, meta, body)); err != nil {
		t.Fatal(err)
	}
	y := &m.layers[0]
	for i, n := range [][]float32{y.before, y.after, y.beforeInner, y.afterDown} {
		if len(n) != hidden || n[5] != float32(i)+1 {
			t.Errorf("norm %d is %v", i, n)
		}
	}
	if len(m.norm) != hidden || m.norm[5] != 4 {
		t.Errorf("the last norm is %v", m.norm)
	}
	in := made["attn_qgkv"]
	got, want := make([]float32, inner), make([]float32, inner)
	for i, p := range []struct {
		m, of *mat
		first int
	}{{&y.q, &in, 0}, {&y.gate, &in, heads}, {&y.k, &in, 2 * heads}, {&y.v, &in, 2*heads + shared}} {
		p.m.row(1, got)
		p.of.row(p.first+1, want)
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("part %d of attn_qgkv is another", i)
		}
	}
	for name, m := range map[string]mat{"attn_output": y.o, "ffn_gate": y.open, "ffn_up": y.up, "ffn_down": y.down} {
		if w := made[name]; m.rows != w.rows || m.cols != w.cols || m.t.rate != w.t.rate || !bytes.Equal(m.t.codes, w.t.codes) {
			t.Errorf("%s is another", name)
		}
	}

	c.Inner = 384
	if err := m.takeTrellis(writePack(t, meta, body)); err == nil || !strings.Contains(err.Error(), "ffn_gate") {
		t.Errorf("another width: %v", err)
	}
	c.Inner = inner
	if err := m.takeTrellis(writePack(t, meta, body[:len(body)-2])); err == nil || !strings.Contains(err.Error(), "outside") {
		t.Errorf("a short section: %v", err)
	}
	delete(tensors, "output_norm.weight")
	if err := m.takeTrellis(writePack(t, meta, body)); err == nil || !strings.Contains(err.Error(), "no tensor output_norm") {
		t.Errorf("a tensor less: %v", err)
	}
	meta["arch"] = "other"
	if err := m.takeTrellis(writePack(t, meta, body)); err == nil {
		t.Error("another model is no error")
	}
}
