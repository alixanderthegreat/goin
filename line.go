package main

import (
	"slices"
	"sync"
)

// line is a lock that is given in the order it was asked for.
type line struct {
	mu    sync.Mutex
	held  bool
	queue []waiter
}

type waiter struct {
	turn chan struct{} // closed when it comes
	work int           // how much there is to do, by which others let it go first
}

func (l *line) lock(work int) {
	l.mu.Lock()
	if !l.held {
		l.held = true
		l.mu.Unlock()
		return
	}
	turn := l.join(work)
	l.mu.Unlock()
	<-turn
}

func (l *line) unlock() {
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.queue) == 0 {
		l.held = false
		return
	}
	l.next()
}

// yield goes to the end of the line if anyone in it has less to do, and tells whether it did. The caller has the lock,
// before and after.
func (l *line) yield(work int) bool {
	l.mu.Lock()
	if !slices.ContainsFunc(l.queue, func(w waiter) bool { return w.work < work }) {
		l.mu.Unlock()
		return false
	}
	turn := l.join(work)
	l.next()
	l.mu.Unlock()
	<-turn
	return true
}

func (l *line) join(work int) chan struct{} {
	turn := make(chan struct{})
	l.queue = append(l.queue, waiter{turn, work})
	return turn
}

func (l *line) next() {
	close(l.queue[0].turn)
	l.queue = l.queue[1:]
}
