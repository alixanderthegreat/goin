package main

import (
	"context"
	"errors"
	"slices"
)

// A live conversation outgrows what it may remember, mostly with pictures: one a second is some 110 tokens, and a second of talk 20. So the
// old pictures go first, and the first units only when that isn't enough. A model like this can't forget a part of what it read: it has to
// read the rest again. That takes seconds, so another talk of the server reads it while the conversation goes on, and then takes over.
const (
	liveMost   = 1 << 16 // the tokens a conversation remembers
	liveSights = 60      // the last units, which keep their pictures if there is any room
)

// liveCopy is a shorter past of a conversation that another talk is reading.
type liveCopy struct {
	k     *talk
	ids   []int
	start int // of its units
	units []int
	from  int // what of the conversation's tokens and units came after it
	unit  int
	stop  context.CancelFunc
	done  chan error
}

// hold makes k the conversation's.
func (l *live) hold(k *talk) error {
	e, ok := k.e.(liveEars)
	if !ok {
		return errors.New("the engine can't hear a live sound")
	}
	e.mind(true)
	l.k, l.drafts, k.drafts = k, k.drafts, 0
	return nil
}

// leave gives the conversation's talk back.
func (l *live) leave() {
	l.k.e.(liveEars).mind(false)
	l.k.drafts = l.drafts
	l.k.show(nil)
	l.k.in.give(l.k)
}

func (l *live) most() int { return min(liveMost, l.k.in.size) }

// lens gives the tokens of a unit, and how many of them are its picture's, which come second.
func (l *live) lens(i int) (all, sight int) {
	end := len(l.ids)
	if i+1 < len(l.units) {
		end = l.units[i+1]
	}
	u := l.ids[l.units[i]:end]
	if len(u) > 1 && u[1] == l.m.video {
		sight = slices.Index(u, l.m.videoEnd)
	}
	return len(u), sight
}

// spare tells how much to forget to be well below the most: the first units' pictures, and the first units.
func (l *live) spare() (blind, drop int) {
	n, left := len(l.units), len(l.ids)
	for ; blind < n-liveSights && left > l.most()/4; blind++ {
		_, sight := l.lens(blind)
		left -= sight
	}
	for ; drop < n-1 && left > l.most()/2; drop++ {
		all, sight := l.lens(drop)
		if drop < blind {
			all -= sight
		}
		left -= all
	}
	return max(blind, drop), drop
}

// shorter writes the conversation without the first units, and the pictures of those before blind.
func (l *live) shorter(blind, drop int) (ids, units []int, start int) {
	ids = l.prefix()
	start = len(ids)
	for i := drop; i < len(l.units); i++ {
		units = append(units, len(ids))
		all, sight := l.lens(i)
		u := l.ids[l.units[i]:][:all]
		if i < blind {
			ids, u = append(ids, u[0]), u[1+sight:]
		}
		ids = append(ids, u...)
	}
	return ids, units, start
}

// among gives those of the conversation's pictures and sounds that ids have.
func (l *live) among(ids []int) pictures {
	seen := pictures{}
	for _, id := range ids {
		if p, _ := l.seen.of(id); p != nil {
			seen[p.id] = p
		}
	}
	return seen
}

// anew has the model read the conversation from its system's part on, without what spare or the caller says. Nothing else goes on
// meanwhile.
func (l *live) anew(ctx context.Context, blind, drop int) error {
	l.forgo()
	l.ids, l.units, l.system = l.shorter(blind, drop)
	l.seen, l.patience = l.among(l.ids), 0
	l.k.show(l.seen)
	_, _, err := l.k.read(ctx, l.ids, l.system)
	return err
}

// tend keeps the conversation within what it may remember. It is for the time between two units.
func (l *live) tend(ctx context.Context) error {
	if c := l.copy; c != nil {
		select {
		case err := <-c.done:
			if err != nil {
				l.drop(c)
				l.patience = len(l.units) + liveSights
			} else if err := l.follow(c); err != nil {
				return err
			}
		default:
		}
	}
	most := l.most()
	if len(l.ids) > most-most/8 { // no talk was free, or it took too long
		blind, drop := l.spare()
		return l.anew(ctx, blind, drop)
	}
	if l.copy != nil || len(l.ids) <= most-most/4 || len(l.units) < l.patience {
		return nil
	}
	blind, drop := l.spare()
	c := &liveCopy{from: len(l.ids), unit: len(l.units), done: make(chan error, 1)}
	c.ids, c.units, c.start = l.shorter(blind, drop)
	if c.k = l.k.in.spare(c.ids); c.k == nil {
		return nil
	}
	c.k.show(l.among(c.ids))
	ctx, c.stop = context.WithCancel(ctx)
	// The next copy parts from this one where its first picture goes.
	cuts := []int{c.start}
	if blind > drop && blind-drop < len(c.units) {
		cuts = append(cuts, c.units[blind-drop])
	}
	go func() {
		_, _, err := c.k.read(ctx, c.ids, cuts...)
		c.done <- err
	}()
	l.copy = c
	return nil
}

// follow goes on with the talk that has read c. What came after c is read with the next unit.
func (l *live) follow(c *liveCopy) error {
	l.copy = nil
	c.stop()
	moved := len(c.ids) - c.from
	c.ids = append(c.ids, l.ids[c.from:]...)
	for _, at := range l.units[c.unit:] {
		c.units = append(c.units, at+moved)
	}
	seen := l.among(c.ids)
	l.leave()
	if err := l.hold(c.k); err != nil {
		return err
	}
	l.ids, l.units, l.system, l.seen, l.patience = c.ids, c.units, c.start, seen, 0
	l.k.show(seen)
	return nil
}

// drop gives c's talk back, once it has stopped.
func (l *live) drop(c *liveCopy) {
	l.copy = nil
	c.stop()
	c.k.show(nil)
	c.k.in.give(c.k)
}

// forgo ends the reading of a copy.
func (l *live) forgo() {
	if c := l.copy; c != nil {
		c.stop()
		<-c.done
		l.drop(c)
	}
}
