package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// pack writes the checkpoint in src to dst in the packed form. It overwrites nothing.
func pack(src, dst string) (err error) {
	l, err := open(src)
	if err != nil {
		return err
	}
	if l.packed {
		return fmt.Errorf("%s is already packed", src)
	}
	m, err := newModel(l)
	if err != nil {
		return err
	}
	conf, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		return err
	}
	for _, name := range append([]string{"model.safetensors", partsFile, "ngram.txt", "config.json"}, textFiles...) { // now, not after hours of work
		if _, err := os.Lstat(filepath.Join(dst, name)); err == nil {
			return fmt.Errorf("%s already has a %s", dst, name)
		}
	}
	if err := os.MkdirAll(dst, 0o777); err != nil {
		return err
	}
	var made []string
	defer func() {
		if err != nil {
			for _, path := range made {
				os.Remove(path)
			}
		}
	}()
	write := func(name string, fill func(io.Writer) error) error {
		path := filepath.Join(dst, name)
		f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o666)
		if err != nil {
			return err
		}
		made = append(made, path)
		return errors.Join(fill(f), f.Sync(), f.Close())
	}
	if err := write("model.safetensors", l.writeTensors); err != nil {
		return err
	}
	if names := l.parts(); len(names) > 0 {
		if err := write(partsFile, func(w io.Writer) error { return l.writeParts(w, names) }); err != nil {
			return err
		}
	}
	if m.ple != nil {
		var lines strings.Builder
		for _, s := range m.ple.table {
			path, err := relative(dst, s.path)
			if err != nil {
				return err
			}
			size := 2
			if s.f != nil {
				size = 4
			}
			fmt.Fprintf(&lines, "%s\t%d\t%d\t%d\n", path, s.offset, s.rows, size)
		}
		if err := write("ngram.txt", func(w io.Writer) error { _, err := io.WriteString(w, lines.String()); return err }); err != nil {
			return err
		}
	}
	for _, name := range textFiles { // a checkpoint may lack them, and then the packed one only takes token ids
		data, err := os.ReadFile(filepath.Join(src, name))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		} else if err != nil {
			return err
		}
		if err := write(name, func(w io.Writer) error { _, err := w.Write(data); return err }); err != nil {
			return err
		}
	}
	return write("config.json", func(w io.Writer) error { _, err := w.Write(conf); return err })
}

// partsFile has the tensors that aren't the language model's, as they were.
const partsFile = "parts.safetensors"

func (l *loader) parts() (names []string) {
	for name := range l.tensors {
		if l.c.plain && isPart(name) {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return names
}

func (l *loader) writeParts(w io.Writer, names []string) error {
	header, at := map[string]entry{}, 0
	for _, name := range names {
		t := l.tensors[name]
		end := at + len(t.data)
		header[name] = entry{t.dtype, [2]int{t.rows, t.cols}, [2]int{at, end}}
		at = end
	}
	if err := writeHeader(w, header); err != nil {
		return err
	}
	for _, name := range names {
		if _, err := w.Write(l.tensors[name].data); err != nil {
			return err
		}
	}
	return nil
}

// entry is what a safetensors file's header tells of a tensor.
type entry struct {
	Dtype   string `json:"dtype"`
	Shape   [2]int `json:"shape"`
	Offsets [2]int `json:"data_offsets"`
}

func writeHeader(w io.Writer, header map[string]entry) error {
	text, err := json.Marshal(header)
	if err != nil {
		return err
	}
	for len(text)%8 != 0 {
		text = append(text, ' ')
	}
	_, err = w.Write(append(binary.LittleEndian.AppendUint64(nil, uint64(len(text))), text...))
	return err
}

func (l *loader) writeTensors(w io.Writer) error {
	header, at := map[string]entry{}, 0
	for _, p := range l.plan {
		e := entry{Dtype: "BF16"}
		if p.ints != nil {
			e.Dtype, e.Shape = "I64", [2]int{1, len(p.ints) / 8}
		} else {
			if p.q4 {
				e.Dtype = "Q4"
			}
			for _, m := range p.parts {
				e.Shape = [2]int{e.Shape[0] + m.rows, m.cols}
			}
		}
		end := at + e.Shape[0]*rowBytes(e.Dtype, e.Shape[1])
		e.Offsets, at = [2]int{at, end}, end
		header[p.name] = e
	}
	if err := writeHeader(w, header); err != nil {
		return err
	}
	for _, p := range l.plan {
		if _, err := w.Write(p.ints); err != nil {
			return err
		}
		for _, m := range p.parts {
			if err := writeRows(w, &m, p.q4); err != nil {
				return err
			}
		}
	}
	return nil
}

// writeRows converts and writes a few rows at a time, as a whole matrix may not fit in memory.
func writeRows(w io.Writer, m *mat, q4 bool) error {
	const batch = 16
	size := 2 * m.cols
	if q4 {
		size = q4RowBytes(m.cols)
	}
	out := make([]byte, min(m.rows, 64*batch)*size)
	for first := 0; first < m.rows; first += 64 * batch {
		n := min(64*batch, m.rows-first)
		par((n+batch-1)/batch, func(j int) {
			x := make([]float32, m.cols)
			for i := j * batch; i < min((j+1)*batch, n); i++ {
				m.row(first+i, x)
				if q4 {
					packQ4(out[i*size:][:size], x)
				} else {
					for k, v := range x {
						copy(out[i*size+2*k:], toBF16(v))
					}
				}
			}
		})
		if _, err := w.Write(out[:n*size]); err != nil {
			return err
		}
	}
	return nil
}

// toBF16 rounds to the nearest, a tie to the even one.
func toBF16(x float32) []byte {
	return binary.LittleEndian.AppendUint16(nil, uint16(math.Float32bits(roundBF16(x))>>16))
}

// roundBF16 gives the f32 that has the value of x as a bf16.
func roundBF16(x float32) float32 {
	b := math.Float32bits(x)
	return math.Float32frombits((b + 0x7fff + b>>16&1) &^ 0xffff)
}

func packQ4(row []byte, x []float32) {
	codes := row[4*groupsOf(len(x)):]
	for g := range groupsOf(len(x)) {
		part := x[g*group : min((g+1)*group, len(x))]
		var big float32
		for _, v := range part {
			if max(v, -v) > max(big, -big) {
				big = v
			}
		}
		scale := big / -8
		binary.LittleEndian.PutUint32(row[4*g:], math.Float32bits(scale))
		var code [group]byte
		for i := range code {
			code[i] = 8
			if i < len(part) && scale != 0 {
				code[i] = byte(min(max(math.Round(float64(part[i]/scale))+8, 0), 15))
			}
		}
		for i := range 16 {
			codes[g*16+i] = code[i] | code[i+16]<<4
		}
	}
}

// relative gives file's path from the folder dir, so that the two can be moved or mounted together. A ".." is taken from
// where a folder really is, so links are followed first.
func relative(dir, file string) (string, error) {
	var err error
	for _, p := range []*string{&dir, &file} {
		if *p, err = filepath.Abs(*p); err != nil {
			return "", err
		}
		if *p, err = filepath.EvalSymlinks(*p); err != nil {
			return "", err
		}
	}
	return filepath.Rel(dir, file)
}
