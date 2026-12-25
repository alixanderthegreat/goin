package main

import (
	"errors"
	"fmt"
	"math"
)

const (
	mostFrames = 768 // the reference's max_frames
	// The checkpoint's bounds for a video, on the pixels of all its frames together.
	leastVideo = 1 << 12
	mostVideo  = 3 << 23
	usualRate  = 2 // frames a second, if the sender doesn't say
)

// video is a clip as the model takes it: its frames two by two, each two of them one picture, and when they are, in seconds.
type video struct {
	pairs []*picture
	times []float64
}

// readVideo makes a video of its frames, which are data URLs, sent so many to a second. No frame has more pixels than most.
func readVideo(urls []string, rate float64, most int) (*video, error) {
	v, err := qwenLens.video(urls, rate, mostFrames, cubic, func(n, h, w int) (rows, cols int) { return fitVideo(n, h, w, most) })
	if err != nil {
		return nil, err
	}
	for i := range v.times { // the middle of the two frames
		v.times[i] = (v.times[i] + float64(min(2*i+1, len(urls)-1))/rate) / 2
	}
	return v, nil
}

// video reads frames of equal size, and makes each as large as fit says. Its times are those of the pairs' first frames.
func (l lens) video(urls []string, rate float64, most int, f filter, fit func(n, h, w int) (rows, cols int)) (*video, error) {
	n := len(urls)
	if n < 2 || n > most {
		return nil, fmt.Errorf("%d frames: want 2 to %d", n, most)
	}
	if !(rate >= 1e-4 && rate <= 1000) {
		return nil, errors.New("fps is out of range")
	}
	frames := make([][]uint8, n)
	var w, h, rows, cols int
	for i, url := range urls {
		rgb, wide, high, err := readImage(url)
		if err != nil {
			return nil, fmt.Errorf("frame %d: %w", i, err)
		}
		if i == 0 {
			w, h = wide, high
			rows, cols = fit(n, h, w)
		} else if wide != w || high != h {
			return nil, fmt.Errorf("frame %d is %dx%d, and the first %dx%d", i, wide, high, w, h)
		}
		frames[i] = resize(rgb, w, h, cols*l.line(), rows*l.line(), f)
	}
	v := &video{}
	for i := 0; i < n; i += 2 {
		j := min(i+1, n-1) // the last of an odd number is its own second
		v.pairs = append(v.pairs, l.frames(frames[i], frames[j], rows, cols))
		v.times = append(v.times, float64(i)/rate)
	}
	return v, nil
}

// fitVideo gives the rows and columns of tokens for each of n frames, by the reference's smart_resize for videos, and then
// for a picture of at most so many pixels.
func fitVideo(n, h, w, most int) (rows, cols int) {
	if h < tokenLine || w < tokenLine {
		by := max(tokenLine/float64(h), tokenLine/float64(w))
		h, w = int(float64(h)*by), int(float64(w)*by)
	}
	frames := float64((n + 1) / 2 * 2)
	area := frames * float64(h) * float64(w)
	to := func(f func(float64) float64, by float64) (rows, cols int) {
		return max(int(f(float64(h)*by/tokenLine)), 1), max(int(f(float64(w)*by/tokenLine)), 1)
	}
	rows, cols = to(math.RoundToEven, 1)
	if all := frames * float64(rows*cols*tokenPixels); all > mostVideo {
		rows, cols = to(math.Floor, 1/math.Sqrt(area/mostVideo))
	} else if all < leastVideo {
		rows, cols = to(math.Ceil, math.Sqrt(leastVideo/area))
	}
	if rows*cols*tokenPixels > most {
		rows, cols = to(math.Floor, math.Sqrt(float64(most)/(float64(h)*float64(w))))
	}
	return rows, cols
}
