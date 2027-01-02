package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
)

const (
	packHeader  = 64 << 10
	packAlign   = 2 << 20 // where a section may begin
	tensorAlign = 4096    // where a tensor may, in its section
)

// packSection is a section on its way into a pack.
type packSection struct {
	name   string
	pieces [][]byte // each at the next multiple of tensorAlign
	size   int
}

// add puts a tensor in the section, and gives its place there.
func (s *packSection) add(data []byte) (at int) {
	at = roundUp(s.size, tensorAlign)
	s.pieces, s.size = append(s.pieces, data), at+len(data)
	return at
}

func roundUp(n, to int) int { return (n + to - 1) / to * to }

// writeSections writes a pack of sections to dst, by way of a file beside it. The form is that of version 2 in Skalith's FORMAT.md.
func writeSections(dst string, sections ...*packSection) (err error) {
	f, err := os.Create(dst + ".new")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	head, end := make([]byte, packHeader), packHeader
	copy(head, "BASALTMF")
	binary.LittleEndian.PutUint32(head[8:], 2)
	binary.LittleEndian.PutUint32(head[12:], uint32(len(sections)))
	gap := make([]byte, tensorAlign)
	for i, s := range sections {
		from, at, sum := roundUp(end, packAlign), 0, sha256.New()
		for _, p := range s.pieces {
			start := roundUp(at, tensorAlign)
			sum.Write(gap[:start-at])
			sum.Write(p)
			if _, err := f.WriteAt(p, int64(from+start)); err != nil {
				return err
			}
			at = start + len(p)
		}
		e := head[64+128*i:]
		copy(e, s.name)
		binary.LittleEndian.PutUint64(e[64:], uint64(from))
		binary.LittleEndian.PutUint64(e[72:], uint64(s.size))
		copy(e[80:], sum.Sum(nil))
		end = from + s.size
	}
	binary.LittleEndian.PutUint64(head[16:], uint64(end))
	if _, err := f.WriteAt(head, 0); err != nil {
		return err
	}
	return errors.Join(f.Sync(), os.Rename(f.Name(), dst))
}

// packMeta is the section that says what the others hold.
func packMeta(tensors map[string]*packTensor) (*packSection, error) {
	var b bytes.Buffer
	err := json.NewEncoder(&b).Encode(map[string]any{"format": "basalt", "version": 2, "arch": "museglimmer", "made_by": "goin",
		"license": map[string]string{"name": "Apache-2.0"}, "tensors": tensors,
		"stq": map[string]string{"codebook": "pair1-w16-v1", "tile_order": "pair_major", "tensors_section": "stq"}})
	s := &packSection{name: "meta"}
	s.add(b.Bytes())
	return s, err
}
