package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

// The model learned JSON as Python's json.dumps(json.loads(x), ensure_ascii=False) writes it, and the client's
// order of keys must stay, so encoding/json's own maps and output won't do.

// value is any JSON.
type value struct {
	kind   byte // of its first character: { [ " 0 t f n
	text   string
	keys   []string // an object's, in order
	fields map[string]value
	items  []value
}

func parseValue(data []byte) (v value, err error) {
	d := json.NewDecoder(bytes.NewReader(data))
	d.UseNumber()
	if v, err = readValue(d); err != nil {
		return v, err
	}
	if _, err := d.Token(); err != io.EOF {
		return v, errors.New("more after the JSON value")
	}
	return v, nil
}

func readValue(d *json.Decoder) (v value, err error) {
	token, err := d.Token()
	if err != nil {
		return v, err
	}
	switch x := token.(type) {
	case nil:
		v.kind = 'n'
	case bool:
		if v.kind = 'f'; x {
			v.kind = 't'
		}
	case string:
		v.kind, v.text = '"', x
	case json.Number:
		v.kind, v.text = '0', x.String()
	case json.Delim:
		v.kind = byte(x)
		if x == '{' {
			v.fields = map[string]value{}
		}
		for d.More() {
			var key json.Token
			if x == '{' {
				if key, err = d.Token(); err != nil {
					return v, err
				}
			}
			item, err := readValue(d)
			if err != nil {
				return v, err
			}
			if x == '[' {
				v.items = append(v.items, item)
				continue
			}
			k := key.(string)
			if _, ok := v.fields[k]; !ok {
				v.keys = append(v.keys, k)
			}
			v.fields[k] = item
		}
		_, err = d.Token()
	}
	return v, err
}

func (v value) String() string {
	var b strings.Builder
	v.write(&b)
	return b.String()
}

func (v value) write(b *strings.Builder) {
	switch v.kind {
	case 'n':
		b.WriteString("null")
	case 't':
		b.WriteString("true")
	case 'f':
		b.WriteString("false")
	case '0':
		b.WriteString(pyNumber(v.text))
	case '"':
		pyQuote(b, v.text)
	case '[':
		b.WriteByte('[')
		for i, x := range v.items {
			if i > 0 {
				b.WriteString(", ")
			}
			x.write(b)
		}
		b.WriteByte(']')
	case '{':
		b.WriteByte('{')
		for i, k := range v.keys {
			if i > 0 {
				b.WriteString(", ")
			}
			pyQuote(b, k)
			b.WriteString(": ")
			v.fields[k].write(b)
		}
		b.WriteByte('}')
	}
}

func pyQuote(b *strings.Builder, s string) {
	b.WriteByte('"')
	for _, r := range s {
		if i := strings.IndexRune("\"\\\n\r\t\f\b", r); i >= 0 {
			b.WriteByte('\\')
			b.WriteByte(`"\nrtfb`[i])
		} else if r < 0x20 {
			fmt.Fprintf(b, `\u%04x`, r)
		} else {
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
}

// pyNumber writes a JSON number as Python does after reading it: an integer as it is, anything else as a float.
func pyNumber(s string) string {
	if !strings.ContainsAny(s, ".eE") {
		if s == "-0" {
			return "0"
		}
		return s
	}
	x, _ := strconv.ParseFloat(s, 64) // out of range gives an infinity, as in Python
	if math.IsInf(x, 0) {
		return strings.Replace(strconv.FormatFloat(x, 'g', -1, 64), "Inf", "Infinity", 1)[btoi(x > 0):]
	}
	short := strconv.FormatFloat(x, 'e', -1, 64)
	_, exponent, _ := strings.Cut(short, "e")
	if e, _ := strconv.Atoi(exponent); x != 0 && (e < -4 || e >= 16) {
		return short
	}
	short = strconv.FormatFloat(x, 'f', -1, 64)
	if !strings.Contains(short, ".") {
		short += ".0"
	}
	return short
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}
