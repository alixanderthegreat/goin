package main

import (
	"context"
	"errors"
	"slices"
)

// mark is what an engine needs to go back to a point in its sequence.
type mark struct {
	pos    int
	recent []int         // the n-gram table's tokens
	state  [][][]float32 // by card, then buffer
}

// engine is what a talk needs of gpus.
type engine interface {
	feed(ctx context.Context, ids []int, want bool) (logits []float32, n int, err error)
	save() (*mark, error)
	restore(*mark) error
	reset() error
}

// maxMarks limits a talk's marks. Each takes 66 MB of the host's memory for the 35B, however long the talk is.
const maxMarks = 16

// talk is a conversation. Each request brings all of it, and only what differs from the last one is read again.
type talk struct {
	e     engine
	ids   []int   // what the engine has read
	marks []*mark // oldest first, all within ids
	lost  bool    // the engine failed part way, so what it holds is unknown
}

func newTalk(e engine) (*talk, error) { return &talk{e: e}, e.reset() }

// read makes the talk ids, and gives the logits after them and how many tokens it didn't have to read. It leaves
// marks at cuts, which are lengths in rising order: places where a later request is likely to part from this one.
// When ctx ends, what was read by then stays, and the same request can go on from there.
func (t *talk) read(ctx context.Context, ids []int, cuts ...int) (logits []float32, reused int, err error) {
	if len(ids) == 0 {
		return nil, 0, errors.New("nothing to read")
	}
	if !slices.IsSorted(cuts) {
		return nil, 0, errors.New("the cuts aren't in order")
	}
	if reused, err = t.rewind(ids); err != nil {
		return nil, 0, err
	}
	for _, cut := range cuts {
		if cut <= 0 || cut < len(t.ids) || cut > len(ids) {
			continue
		}
		if cut > len(t.ids) {
			if logits, err = t.feed(ctx, ids[len(t.ids):cut], cut == len(ids)); err != nil {
				return nil, 0, err
			}
		}
		if err = t.mark(); err != nil {
			return nil, 0, err
		}
	}
	if len(t.ids) < len(ids) {
		logits, err = t.feed(ctx, ids[len(t.ids):], true)
	}
	return logits, reused, err
}

// step adds one token.
func (t *talk) step(id int) ([]float32, error) {
	if t.lost {
		return nil, errors.New("the conversation was lost to an earlier error")
	}
	return t.feed(context.Background(), []int{id}, true)
}

// rewind goes back as little as it can to where the talk is a start of ids, short of all of it: the last token
// must be read for its logits. It gives the length left.
func (t *talk) rewind(ids []int) (int, error) {
	same := 0
	for same < min(len(t.ids), len(ids)-1) && t.ids[same] == ids[same] {
		same++
	}
	if !t.lost && same == len(t.ids) {
		return same, nil
	}
	for n := len(t.marks); n > 0 && t.marks[n-1].pos > same; n-- {
		t.marks = t.marks[:n-1]
	}
	if n := len(t.marks); n > 0 && !t.lost {
		k := t.marks[n-1]
		if err := t.e.restore(k); err != nil {
			t.lost = true
			return 0, err
		}
		t.ids = t.ids[:k.pos]
		return k.pos, nil
	}
	if err := t.e.reset(); err != nil {
		t.lost = true
		return 0, err
	}
	t.ids, t.marks, t.lost = t.ids[:0], nil, false
	return 0, nil
}

func (t *talk) feed(ctx context.Context, ids []int, want bool) ([]float32, error) {
	logits, n, err := t.e.feed(ctx, ids, want)
	if err != nil && (ctx.Err() == nil || !errors.Is(err, ctx.Err())) {
		t.lost = true
		return nil, err
	}
	t.ids = append(t.ids, ids[:n]...)
	if err != nil {
		return nil, err
	}
	return logits, nil
}

// mark saves where the talk is. Over the limit the oldest goes, but for the first: that is likely the system
// prompt's, which most requests share.
func (t *talk) mark() error {
	if n := len(t.marks); n > 0 && t.marks[n-1].pos == len(t.ids) {
		return nil
	}
	k, err := t.e.save()
	if err != nil {
		t.lost = true
		return err
	}
	if len(t.marks) == maxMarks {
		t.marks = slices.Delete(t.marks, 1, 2)
	}
	t.marks = append(t.marks, k)
	return nil
}
