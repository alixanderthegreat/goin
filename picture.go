package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"strings"
)

const (
	patchSide   = 16 // pixels
	tokenSide   = 2  // patches: a token is a square of them
	tokenLine   = tokenSide * patchSide
	tokenPixels = tokenLine * tokenLine
	patchValues = 3 * patchSide * patchSide

	leastPixels = 1 << 16 // what a smaller picture is enlarged to
	mostPixels  = 1 << 24
	// A sender's picture may be this large before it is made to fit.
	mostSent = 100 << 20
)

// picture is an image made to fit the model. In a prompt it is rows*cols tokens. Two frames of a video are one too.
type picture struct {
	id         int // its first token's
	rows, cols int
	lens       lens
	rgb        []uint8
	second     []uint8   // a video's later frame of the two, or nil
	vectors    []float32 // what its tokens are to the model, once the tower has seen it
	sound      []float32 // its samples if it is no picture but a sound, whose tokens are in one row
	scene      *scene    // the views it is made of and its tokens, in one row, if it is MiniCPM-o's
}

// lens is how a model's tower takes a picture apart.
type lens struct {
	patch  int  // pixels on a side of a patch
	token  int  // patches on a side of a token
	raster bool // the patches go row by row, and not token by token
	nested bool // a token's 16 patches go four by four, in squares
}

func (l lens) line() int   { return l.patch * l.token }
func (l lens) values() int { return 3 * l.patch * l.patch }

var qwenLens = lens{patch: patchSide, token: tokenSide}

// eyes make pictures of what a chat has, as a model wants them.
type eyes interface {
	picture(url string) (*picture, error)
	video(frames []string, rate float64) (*video, error)
}

// hearer is an eyes that takes sounds too.
type hearer interface {
	hear(data string) (*picture, error)
}

// qwenEyes is the most pixels in a picture, or in a video's frame.
type qwenEyes int

func (e qwenEyes) picture(url string) (*picture, error) { return readPicture(url, int(e)) }
func (e qwenEyes) video(frames []string, rate float64) (*video, error) {
	return readVideo(frames, rate, int(e))
}

// Every picture has token ids of its own, made from what is in it: firstPicture or firstFrames, bits of a hash, and the
// token's place. So two prompts are the same if their ids are, whatever pictures they have.
const (
	firstPicture  = 1 << 62
	firstFrames   = firstPicture + 1<<61
	pictureTokens = mostPixels / tokenPixels
)

func newPicture(rgb []uint8, rows, cols int) *picture { return newFrames(rgb, nil, rows, cols) }

// newFrames makes a picture of two frames of a video, or of an image if there is no second.
func newFrames(rgb, second []uint8, rows, cols int) *picture {
	return qwenLens.frames(rgb, second, rows, cols)
}

func (l lens) frames(rgb, second []uint8, rows, cols int) *picture {
	first := firstPicture
	if second != nil {
		first = firstFrames
	}
	id := idOf(first, func(w io.Writer) {
		fmt.Fprintln(w, rows, cols)
		w.Write(rgb)
		w.Write(second)
	})
	return &picture{id: id, rows: rows, cols: cols, lens: l, rgb: rgb, second: second}
}

// idOf gives the first token's id of what write writes.
func idOf(first int, write func(io.Writer)) int {
	h := sha256.New()
	write(h)
	bits := int(binary.LittleEndian.Uint64(h.Sum(nil)) % (1 << 61))
	return first + bits/pictureTokens*pictureTokens
}

// pictures are those of a prompt, by their first token's id.
type pictures map[int]*picture

// of gives the picture that a token is of and its place there, or nil for text.
func (a pictures) of(id int) (*picture, int) {
	if id < firstPicture {
		return nil, 0
	}
	at := id % pictureTokens
	return a[id-at], at
}

// look has see make the vectors of the pictures among ids that have none yet.
func (a pictures) look(ctx context.Context, ids []int, see func(*picture) error) error {
	for _, id := range ids {
		p, _ := a.of(id)
		if p == nil || p.vectors != nil {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := see(p); err != nil {
			return err
		}
	}
	return nil
}

// spot is where a token is for the rotations: a time, a row and a column. Text goes on by one in all three. A picture's
// tokens have the time of its start, and the rows and columns from there on. The fourth is how many more places to leave free after it.
type spot [4]int32

var noSpot = spot{-1, -1, -1} // before the first token

func (a pictures) next(last spot, id int, c *config) (spot, error) {
	n := max(last[0], last[1], last[2]) + 1 + last[3]
	if id >= 0 && id < c.Vocab {
		return spot{n, n, n}, nil
	}
	p, at := a.of(id)
	if p == nil || at >= p.rows*p.cols || len(p.vectors) != p.rows*p.cols*c.Hidden {
		return spot{}, fmt.Errorf("token id %d is outside the vocabulary of %d", id, c.Vocab)
	}
	if p.sound != nil {
		return spot{n, n, n}, nil // as text
	}
	if at > 0 {
		n = last[0]
	}
	if p.scene != nil {
		if at == 0 {
			n += p.scene.apart
		}
		to := p.scene.tokens[at].at
		return spot{n, n + to[1], n + to[2], to[3]}, nil
	}
	return spot{n, n + int32(at/p.cols), n + int32(at%p.cols)}, nil
}

// vector sets x to a token's vector.
func (m *model) vector(a pictures, id int, x []float32) {
	if p, at := a.of(id); p != nil {
		copy(x, p.vectors[at*len(x):])
	} else {
		m.embed.row(id, x)
	}
}

// readPicture makes a picture of a data URL, with at most so many pixels.
func readPicture(url string, most int) (*picture, error) {
	rgb, w, h, err := readImage(url)
	if err != nil {
		return nil, err
	}
	rows, cols := fit(h, w, most)
	return newPicture(resize(rgb, w, h, cols*tokenLine, rows*tokenLine, cubic), rows, cols), nil
}

// readImage gives the pixels of a data URL.
func readImage(url string) (rgb []uint8, w, h int, err error) {
	head, body, ok := strings.Cut(url, ",")
	if !ok || !strings.HasPrefix(head, "data:") || !strings.HasSuffix(head, ";base64") {
		return nil, 0, 0, errors.New("only a data: URL in base64 is supported")
	}
	data, err := base64.StdEncoding.DecodeString(body)
	if err != nil {
		return nil, 0, 0, err
	}
	size, _, err := image.DecodeConfig(bytes.NewReader(data))
	if errors.Is(err, image.ErrFormat) {
		return nil, 0, 0, errors.New("it is neither a PNG, a JPEG nor a GIF")
	} else if err != nil {
		return nil, 0, 0, err
	}
	w, h = size.Width, size.Height
	if w < 1 || h < 1 || w > mostSent/h {
		return nil, 0, 0, fmt.Errorf("%dx%d pixels are too many", w, h)
	}
	if max(w, h) > 200*min(w, h) {
		return nil, 0, 0, fmt.Errorf("%dx%d is too narrow", w, h)
	}
	from, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, 0, 0, err
	}
	all := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(all, all.Rect, image.NewUniform(color.White), image.Point{}, draw.Src) // for what is transparent
	draw.Draw(all, all.Rect, from, from.Bounds().Min, draw.Over)
	rgb = make([]uint8, 3*w*h)
	for i := range w * h {
		copy(rgb[3*i:], all.Pix[4*i:][:3])
	}
	return rgb, w, h, nil
}

// fit gives the rows and columns of tokens for a picture, by the reference's smart_resize.
func fit(h, w, most int) (rows, cols int) {
	to := func(f func(float64) float64, by float64) (rows, cols int) {
		return int(f(float64(h) * by / tokenLine)), int(f(float64(w) * by / tokenLine))
	}
	area := float64(h) * float64(w)
	rows, cols = to(math.RoundToEven, 1)
	if rows*cols*tokenPixels > most {
		rows, cols = to(math.Floor, math.Sqrt(float64(most)/area))
		rows, cols = max(rows, 1), max(cols, 1)
	} else if rows*cols*tokenPixels < leastPixels {
		rows, cols = to(math.Ceil, math.Sqrt(leastPixels/area))
	}
	return rows, cols
}

// taps are the pixels that one is made of when a line of them is resized, and their weights.
type taps struct {
	from int
	w    []float32
}

// filter weighs a pixel by how far it is from the middle of the new one. It is 0 from reach on.
type filter struct {
	reach float64
	at    func(d float64) float64
}

var cubic = filter{2, func(d float64) float64 {
	if d < 1 {
		return (1.5*d-2.5)*d*d + 1
	}
	return ((-0.5*d+2.5)*d-4)*d + 2
}}

var lanczos = filter{3, func(d float64) float64 {
	if d == 0 {
		return 1
	}
	x := math.Pi * d
	return math.Sin(x) / x * math.Sin(x/3) / (x / 3)
}}

// tapsFor spans more pixels the more a line shrinks.
func tapsFor(n, to int, f filter) []taps {
	all, step := make([]taps, to), float64(n)/float64(to)
	wide := max(step, 1)
	for i := range all {
		at := (float64(i) + 0.5) * step
		from, end := max(0, int(at-f.reach*wide+0.5)), min(n, int(at+f.reach*wide+0.5))
		w, sum := make([]float64, end-from), 0.0
		for j := range w {
			if d := math.Abs((float64(from+j) + 0.5 - at) / wide); d < f.reach {
				w[j] = f.at(d)
			}
			sum += w[j]
		}
		all[i] = taps{from, make([]float32, len(w))}
		for j := range w {
			all[i].w[j] = float32(w[j] / sum)
		}
	}
	return all
}

func toByte(x float32) uint8 { return uint8(min(max(x, 0), 255) + 0.5) }

// resize scales an RGB image, first its rows and then its columns, as Pillow and torch do.
func resize(rgb []uint8, w, h, toW, toH int, f filter) []uint8 {
	if toW != w {
		out, all := make([]uint8, 3*toW*h), tapsFor(w, toW, f)
		par(h, func(y int) {
			row, to := rgb[3*w*y:][:3*w], out[3*toW*y:][:3*toW]
			for x, t := range all {
				var r, g, b float32
				from := row[3*t.from:][:3*len(t.w)]
				for j, k := range t.w {
					r += k * float32(from[3*j])
					g += k * float32(from[3*j+1])
					b += k * float32(from[3*j+2])
				}
				to[3*x], to[3*x+1], to[3*x+2] = toByte(r), toByte(g), toByte(b)
			}
		})
		rgb, w = out, toW
	}
	if toH != h {
		out, all := make([]uint8, 3*w*toH), tapsFor(h, toH, f)
		par(toH, func(y int) {
			sum, t := make([]float32, 3*w), all[y]
			for j, k := range t.w {
				for x, v := range rgb[3*w*(t.from+j):][:3*w] {
					sum[x] += k * float32(v)
				}
			}
			for x, v := range sum {
				out[3*w*y+x] = toByte(v)
			}
		})
		rgb = out
	}
	return rgb
}

// patches is how many the tower sees.
func (p *picture) patches() int { return p.rows * p.cols * p.lens.token * p.lens.token }

// patch gives the row and column of the tower's i-th patch.
func (p *picture) patch(i int) (row, col int) {
	side := p.lens.token
	if p.lens.raster {
		return i / (p.cols * side), i % (p.cols * side)
	}
	token, in := i/(side*side), i%(side*side)
	if p.lens.nested {
		in = in/8*8 + in/4%2*2 + in/2%2*4 + in%2 // from squares of four to rows
	}
	return token/p.cols*side + in/side, token%p.cols*side + in%side
}

// values gives the patches' pixels in a frame, from -1 to 1: a patch's reds, then its greens and blues.
func (p *picture) values(rgb []uint8) []float32 {
	side, each := p.lens.patch, p.lens.values()
	x := make([]float32, p.patches()*each)
	line := p.cols * p.lens.line()
	par(p.patches(), func(i int) {
		row, col := p.patch(i)
		to := x[i*each:][:each]
		for y := range side {
			from := rgb[3*((row*side+y)*line+col*side):][:3*side]
			for j, v := range from {
				to[(j%3*side+y)*side+j/3] = (float32(v) - 127.5) / 127.5
			}
		}
	})
	return x
}
