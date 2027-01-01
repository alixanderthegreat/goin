package main

import (
	"context"
	"errors"
	"slices"
	"time"
)

// mark is what an engine needs to go back to a point in its sequence.
type mark struct {
	pos    int
	recent []int         // the n-gram table's tokens
	state  [][][]float32 // by card, then buffer
	logits []float32     // after the last token, if a request ended here: the same request again needs no more
}

// engine is what a talk needs of a seq.
type engine interface {
	show(pictures)
	feed(ctx context.Context, ids []int, want bool) (logits []float32, n int, err error)
	save() (*mark, error)
	restore(*mark) error
	reset() error
	place(at int, pages []int32)
}

// roamer is an engine that can often go back without a mark. back says whether it can to its first n tokens.
type roamer interface{ back(n int) bool }

// maxMarks limits a talk's marks. Each takes 66 MB of the host's memory for Qwen4, however long the talk is, and up to 80 MB for Muse Glimmer.
const maxMarks = 16

// talk is a conversation. Each request brings all of it, and only what differs from the last one is read again.
type talk struct {
	e     engine
	ids   []int   // what the engine has read
	marks []*mark // oldest first, all within ids
	lost  bool    // the engine failed part way, so what it holds is unknown
	moved bool    // the engine isn't at the end of ids, and has to go back to a mark

	drafts int // how many tokens to guess at most, if the engine is a checker
	copier copier
	ahead  fork  // the tokens of the engine's last check
	path   []int // which of them are the end of ids, or none if there was no check since
	tried  int   // the guesses since the last read, and how many were right
	right  int

	returned int // how many tokens the last read got back from the shelf

	in    *talks
	pages []int32
	used  time.Time // when the last request ended
	busy  bool      // a request has it: only that one may change what is above
	waits bool      // for pages
}

func newTalk(e engine) (*talk, error) {
	return &talk{e: e}, e.reset()
}

// show gives the pictures that the next request's tokens are of.
func (t *talk) show(p pictures) { t.e.show(p) }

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
	if err = t.settle(); err != nil {
		return nil, 0, err
	}
	t.tried, t.right = 0, 0
	if err = t.room(ctx, ids); err != nil {
		return nil, 0, err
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
		if logits != nil { // cut is the end
			t.marks[len(t.marks)-1].logits = slices.Clone(logits)
		}
	}
	if len(t.ids) < len(ids) {
		logits, err = t.feed(ctx, ids[len(t.ids):], true)
	} else if reused == len(ids) {
		logits = slices.Clone(t.marks[len(t.marks)-1].logits)
	}
	return logits, reused, err
}

// step adds one token, and gives the logits after it. If there is no room for it, the error is errFull, and the talk stays as it was.
func (t *talk) step(ctx context.Context, id int) ([]float32, error) {
	logits, err := t.take(ctx, id)
	if err == nil && logits == nil {
		return t.answer()
	}
	return logits, err
}

// take is step, but gives no logits if answer has them. best may then do without.
func (t *talk) take(ctx context.Context, id int) ([]float32, error) {
	if t.lost {
		return nil, errors.New("the conversation was lost to an earlier error")
	}
	if len(t.path) > 0 {
		if next := t.ahead.next(t.row(), id); next > 0 { // a guess was right
			t.ids, t.path = append(t.ids, id), append(t.path, next)
			t.right++
			return nil, nil
		}
	}
	if err := t.settle(); err != nil {
		return nil, err
	}
	if n := len(t.ids) + 1; n > len(t.pages)*pageTokens {
		if err := t.in.claim(ctx, t, n, false); err != nil {
			return nil, err
		}
	}
	if e, ok := t.e.(checker); ok && t.drafts > 0 {
		t.ids = append(t.ids, id)
		guess, err := t.guess(e, id)
		if err != nil {
			t.lost = true
			return nil, err
		}
		if len(guess.ids) > 1 {
			n, err := e.check(guess)
			if err != nil {
				t.lost = true
				return nil, err
			}
			guess.cut(n)
			t.ahead, t.path = guess, append(t.path[:0], 0)
			t.tried += n - 1
			return nil, nil
		}
		t.ids = t.ids[:len(t.ids)-1]
	}
	return t.feed(context.Background(), []int{id}, true)
}

// row is which token of the last check is the end of ids.
func (t *talk) row() int { return t.path[len(t.path)-1] }

// guess gives id, the last of ids, and what may come after it: a copy if much is the same, or else what the model expects.
func (t *talk) guess(e checker, id int) (fork, error) {
	copied := t.copier.next(t.ids, t.drafts)
	if len(copied) < sureCopy {
		if own, err := e.guess(id, t.drafts); err != nil || len(own.ids) > 1 {
			return own, err
		}
	}
	return fork{ids: append([]int{id}, copied...)}, nil
}

// best gives the likeliest tokens after ids, from the last check, or nil if the engine doesn't know them.
func (t *talk) best() []scored {
	if e, ok := t.e.(ranker); ok {
		return e.best(t.row())
	}
	return nil
}

// answer gives the logits at the end of ids, from the last check.
func (t *talk) answer() ([]float32, error) {
	logits, err := t.e.(checker).after(t.row())
	t.lost = err != nil
	return logits, err
}

// settle has the engine take back the guesses that weren't asked for.
func (t *talk) settle() error {
	if t.lost || len(t.path) == 0 {
		return nil
	}
	var err error
	if len(t.path) < len(t.ahead.ids) {
		err = t.e.(checker).keep(t.path)
	}
	t.path, t.lost = t.path[:0], err != nil
	return err
}

// rewind goes back as little as it can to where the talk is a start of ids. That is all of it only at a mark with the
// logits: without them the last token must be read. It gives the length left.
func (t *talk) rewind(ids []int) (int, error) {
	n := t.reusable(ids)
	if n > 0 && n == len(t.ids) && !t.moved {
		return n, nil
	}
	if t.cut(n); n > 0 {
		k := &mark{pos: n}
		if i := len(t.marks) - 1; i >= 0 && t.marks[i].pos == n {
			k = t.marks[i]
		}
		if err := t.e.restore(k); err != nil {
			t.lost = true
			return 0, err
		}
		t.moved = false
		return n, nil
	}
	if err := t.e.reset(); err != nil {
		t.lost = true
		return 0, err
	}
	t.lost, t.moved = false, false
	return 0, nil
}

// reusable gives the length that a talk of ids can go on from.
func (t *talk) reusable(ids []int) int {
	if t.lost {
		return 0
	}
	same := 0
	for same < min(len(t.ids), len(ids)) && t.ids[same] == ids[same] {
		same++
	}
	if same == len(ids) {
		if slices.ContainsFunc(t.marks, func(k *mark) bool { return k.pos == same && k.logits != nil }) {
			return same
		}
		same--
	}
	if same == len(t.ids) && !t.moved {
		return same
	}
	return t.markBefore(same)
}

// markBefore gives where the last mark up to n is, or 0. It is n itself if the engine needs no mark for that.
func (t *talk) markBefore(n int) int {
	if r, ok := t.e.(roamer); ok && r.back(n) {
		return n
	}
	for i := len(t.marks) - 1; i >= 0; i-- {
		if t.marks[i].pos <= n {
			return t.marks[i].pos
		}
	}
	return 0
}

// cut takes off the talk's end so that at most n tokens are left, up to a mark. The engine doesn't follow yet.
func (t *talk) cut(n int) {
	if n >= len(t.ids) {
		return
	}
	n = t.markBefore(n)
	t.marks = slices.DeleteFunc(t.marks, func(k *mark) bool { return k.pos > n })
	t.ids, t.moved, t.path = t.ids[:n], true, t.path[:0]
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
