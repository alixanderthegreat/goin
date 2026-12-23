package main

import "sync"

// line is a lock that is given in the order it was asked for.
type line struct {
	mu    sync.Mutex
	held  bool
	queue []chan struct{} // of those who wait, each closed when its turn comes
}

func (l *line) lock() {
	l.mu.Lock()
	if !l.held {
		l.held = true
		l.mu.Unlock()
		return
	}
	turn := l.join()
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

// yield lets everyone who waits go first, and tells whether anyone did. The caller has the lock, before and after.
func (l *line) yield() bool {
	l.mu.Lock()
	if len(l.queue) == 0 {
		l.mu.Unlock()
		return false
	}
	turn := l.join()
	l.next()
	l.mu.Unlock()
	<-turn
	return true
}

func (l *line) join() chan struct{} {
	turn := make(chan struct{})
	l.queue = append(l.queue, turn)
	return turn
}

func (l *line) next() {
	close(l.queue[0])
	l.queue = l.queue[1:]
}
