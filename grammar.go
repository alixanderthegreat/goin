package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// grammar is a set of rules in GBNF, the notation of llama.cpp, that a text has to follow. Each rule is a graph of nodes.
type grammar struct {
	nodes []node
	start []int32  // of each rule
	names []string // of each rule
	root  int
	// The characters fall into kinds that no set tells apart: kind i starts at edges[i].
	edges []rune
	ascii [utf8.RuneSelf]int32
}

// node is a step in a rule. next is what follows it.
type node struct {
	what  byte
	next  int32
	other int32  // nodeSplit: the second way on; nodeCall: the rule
	kinds []bool // nodeSet: the kinds of character it takes
}

const (
	nodeEnd = iota
	nodeSet
	nodeSplit
	nodeCall
)

// Bounds on what a request can make the server do.
const (
	grammarNodes = 1 << 16
	grammarDepth = 500     // of brackets
	grammarCells = 1 << 23 // of the sets
	matcherCells = 1 << 21 // of a matcher's states
)

// runes is a range of characters, both ends in it.
type runes struct{ low, high rune }

// expr is a part of a rule as written.
type expr struct {
	what     byte
	set      []runes
	rule     int
	parts    []expr
	min, max int // exprRepeat: a max of -1 has no bound
}

const (
	exprSequence = iota
	exprChoice
	exprSet
	exprRule
	exprRepeat
)

// parseGrammar reads GBNF. The text has to follow the rule named root.
func parseGrammar(text string) (*grammar, error) {
	p := &grammarParser{s: text, rules: map[string]int{}}
	if !utf8.ValidString(text) {
		return nil, errors.New("it isn't UTF-8")
	}
	p.space(true)
	for p.s != "" && p.err == nil {
		p.rule()
	}
	if p.err != nil {
		return nil, fmt.Errorf("line %d: %w", 1+strings.Count(text[:len(text)-p.left], "\n"), p.err)
	}
	for i, name := range p.names {
		if p.bodies[i] == nil {
			return nil, fmt.Errorf("no rule %q", name)
		}
	}
	root, ok := p.rules["root"]
	if !ok {
		return nil, errors.New(`no rule "root"`)
	}
	g := &grammar{root: root, names: p.names}
	return g, g.compile(p.bodies)
}

type grammarParser struct {
	s      string // what is left
	err    error
	left   int // how much was, at the error
	rules  map[string]int
	names  []string
	bodies []*expr
	depth  int
}

func (p *grammarParser) fail(format string, args ...any) {
	if p.err == nil {
		p.err, p.left = fmt.Errorf(format, args...), len(p.s)
	}
	p.s = ""
}

func (p *grammarParser) take(s string) (ok bool) {
	p.s, ok = strings.CutPrefix(p.s, s)
	return ok
}

// space skips blanks and comments, and the ends of lines if a rule can go on after them.
func (p *grammarParser) space(lines bool) {
	for p.s != "" {
		switch c := p.s[0]; {
		case c == ' ' || c == '\t' || lines && (c == '\n' || c == '\r'):
			p.s = p.s[1:]
		case c == '#':
			if i := strings.IndexAny(p.s, "\r\n"); i >= 0 {
				p.s = p.s[i:]
			} else {
				p.s = ""
			}
		default:
			return
		}
	}
}

func (p *grammarParser) name() int {
	n := 0
	for n < len(p.s) && (p.s[n] == '-' || p.s[n] >= '0' && p.s[n] <= '9' || p.s[n]|0x20 >= 'a' && p.s[n]|0x20 <= 'z') {
		n++
	}
	if n == 0 {
		p.fail("want a rule's name")
		return 0
	}
	name := p.s[:n]
	p.s = p.s[n:]
	i, ok := p.rules[name]
	if !ok {
		i = len(p.names)
		p.rules[name], p.names, p.bodies = i, append(p.names, name), append(p.bodies, nil)
	}
	return i
}

func (p *grammarParser) rule() {
	i := p.name()
	p.space(false)
	if p.err == nil && !p.take("::=") {
		p.fail("want ::= after a rule's name")
	}
	p.space(true)
	body := p.choice(false)
	if p.err == nil && p.s != "" && p.s[0] != '\n' && p.s[0] != '\r' {
		p.fail("unexpected %q", first(p.s))
	}
	if p.err != nil {
		return
	}
	if p.bodies[i] != nil {
		p.fail("a second rule %q", p.names[i])
	}
	p.bodies[i] = &body
	p.space(true)
}

func first(s string) string {
	_, n := utf8.DecodeRuneInString(s)
	return s[:n]
}

// choice reads sequences with | between them. Inside brackets they can go over many lines.
func (p *grammarParser) choice(inside bool) expr {
	all := expr{what: exprChoice}
	for {
		all.parts = append(all.parts, p.sequence(inside))
		if !p.take("|") {
			break
		}
		p.space(true)
	}
	if len(all.parts) == 1 {
		return all.parts[0]
	}
	return all
}

func (p *grammarParser) sequence(inside bool) expr {
	all := expr{what: exprSequence}
	for p.s != "" {
		var e expr
		switch c := p.s[0]; {
		case c == '"':
			p.s = p.s[1:]
			for p.err == nil && !p.take(`"`) {
				r := p.char()
				e.parts = append(e.parts, expr{what: exprSet, set: []runes{{r, r}}})
			}
		case c == '[':
			p.s = p.s[1:]
			e = p.set()
		case c == '.':
			p.s = p.s[1:]
			e = expr{what: exprSet, set: []runes{{0, utf8.MaxRune}}}
		case c == '(':
			p.s = p.s[1:]
			if p.depth++; p.depth > grammarDepth {
				p.fail("too many brackets in each other")
				return all
			}
			p.space(true)
			e = p.choice(true)
			p.depth--
			if p.err == nil && !p.take(")") {
				p.fail("want a )")
			}
		case c == '-' || c >= '0' && c <= '9' || c|0x20 >= 'a' && c|0x20 <= 'z':
			e = expr{what: exprRule, rule: p.name()}
		default:
			return all // a mark that belongs to the caller, or to nobody
		}
		p.space(inside)
		all.parts = append(all.parts, p.repeats(e, inside))
	}
	return all
}

// repeats reads the marks after e that say how often it comes.
func (p *grammarParser) repeats(e expr, inside bool) expr {
	for {
		low, high := 0, -1
		switch {
		case p.take("*"):
		case p.take("+"):
			low = 1
		case p.take("?"):
			high = 1
		case p.take("{"):
			p.space(inside)
			low = p.number()
			p.space(inside)
			high = low
			if p.take(",") {
				p.space(inside)
				if high = -1; p.s != "" && p.s[0] != '}' {
					high = p.number()
					p.space(inside)
				}
			}
			if p.err == nil && !p.take("}") {
				p.fail("want a }")
			}
			if high >= 0 && high < low {
				p.fail("a repeat from %d to %d", low, high)
			}
		default:
			return e
		}
		e = expr{what: exprRepeat, parts: []expr{e}, min: low, max: high}
		p.space(inside)
	}
}

func (p *grammarParser) number() int {
	n := 0
	for n < len(p.s) && p.s[n] >= '0' && p.s[n] <= '9' {
		n++
	}
	x, err := strconv.Atoi(p.s[:n])
	if n == 0 {
		p.fail("want a number")
	} else if err != nil || x > grammarNodes {
		p.fail("more than %d repeats", grammarNodes)
	}
	p.s = p.s[min(n, len(p.s)):]
	return x
}

// char reads a character of a text or a set, which may be escaped.
func (p *grammarParser) char() rune {
	r, n := utf8.DecodeRuneInString(p.s)
	if n == 0 {
		p.fail("the grammar ends in a text or a set")
		return 0
	}
	if r != '\\' {
		p.s = p.s[n:]
		return r
	}
	if len(p.s) < 2 {
		p.fail("the grammar ends in an escape")
		return 0
	}
	digits := 0
	switch c := p.s[1]; c {
	case 'n':
		r = '\n'
	case 'r':
		r = '\r'
	case 't':
		r = '\t'
	case '"', '\\', '[', ']', '-':
		r = rune(c)
	case 'x':
		digits = 2
	case 'u':
		digits = 4
	case 'U':
		digits = 8
	default:
		p.fail(`unknown escape \%s`, first(p.s[1:]))
		return 0
	}
	if digits > 0 {
		x, err := strconv.ParseUint(p.s[2:min(2+digits, len(p.s))], 16, 32)
		if err != nil || len(p.s) < 2+digits || !utf8.ValidRune(rune(x)) || x > utf8.MaxRune {
			p.fail(`\%c wants %d hexadecimal digits of a character`, p.s[1], digits)
			return 0
		}
		r = rune(x)
	}
	p.s = p.s[2+digits:]
	return r
}

func (p *grammarParser) set() expr {
	not := p.take("^")
	var set []runes
	for p.err == nil && !p.take("]") {
		x := runes{low: p.char()}
		x.high = x.low
		if len(p.s) > 1 && p.s[0] == '-' && p.s[1] != ']' {
			p.s = p.s[1:]
			x.high = p.char()
		}
		if x.high < x.low {
			p.fail("a range that ends before it starts")
		}
		set = append(set, x)
	}
	if not {
		slices.SortFunc(set, func(a, b runes) int { return int(a.low - b.low) })
		var rest []runes
		from := rune(0)
		for _, x := range set {
			if x.low > from {
				rest = append(rest, runes{from, x.low - 1})
			}
			from = max(from, x.high+1)
		}
		if from <= utf8.MaxRune {
			rest = append(rest, runes{from, utf8.MaxRune})
		}
		set = rest
	}
	if len(set) == 0 {
		p.fail("a set of no characters")
	}
	return expr{what: exprSet, set: set}
}

const surrogateLow, surrogateHigh = 0xD800, 0xDFFF // not characters, though they have numbers

func (g *grammar) compile(bodies []*expr) error {
	g.edges = []rune{0, surrogateLow, surrogateHigh + 1}
	var sets func(e *expr)
	sets = func(e *expr) {
		for _, x := range e.set {
			g.edges = append(g.edges, x.low)
			if x.high < utf8.MaxRune {
				g.edges = append(g.edges, x.high+1)
			}
		}
		for i := range e.parts {
			sets(&e.parts[i])
		}
	}
	for _, e := range bodies {
		sets(e)
	}
	slices.Sort(g.edges)
	g.edges = slices.Compact(g.edges)
	for i := range g.ascii {
		g.ascii[i] = g.search(rune(i))
	}

	c := compiler{g: g, known: map[*expr][]bool{}}
	for _, e := range bodies {
		g.start = append(g.start, c.add(e, c.node(node{what: nodeEnd})))
	}
	if c.steps > grammarNodes || c.cells > grammarCells {
		return errors.New("it is too large")
	}
	return g.leftRecursion()
}

// kind gives the kind of a character.
func (g *grammar) kind(r rune) int32 {
	if r < utf8.RuneSelf {
		return g.ascii[r]
	}
	return g.search(r)
}

func (g *grammar) search(r rune) int32 {
	i, found := slices.BinarySearch(g.edges, r)
	if !found {
		i--
	}
	return int32(i)
}

type compiler struct {
	g            *grammar
	steps, cells int
	known        map[*expr][]bool // the sets, so that a repeated one takes no room
}

func (c *compiler) node(n node) int32 {
	c.g.nodes = append(c.g.nodes, n)
	return int32(len(c.g.nodes) - 1)
}

// add makes the nodes of e with next after them, and gives the first.
func (c *compiler) add(e *expr, next int32) int32 {
	if c.steps++; c.steps > grammarNodes || c.cells > grammarCells {
		return next
	}
	switch e.what {
	case exprSet:
		return c.node(node{what: nodeSet, next: next, kinds: c.kinds(e)})
	case exprRule:
		return c.node(node{what: nodeCall, next: next, other: int32(e.rule)})
	case exprSequence:
		for i := len(e.parts) - 1; i >= 0; i-- {
			next = c.add(&e.parts[i], next)
		}
	case exprChoice:
		at := c.add(&e.parts[len(e.parts)-1], next)
		for i := len(e.parts) - 2; i >= 0; i-- {
			at = c.node(node{what: nodeSplit, next: c.add(&e.parts[i], next), other: at})
		}
		return at
	case exprRepeat:
		at := next
		if e.max < 0 {
			at = c.node(node{what: nodeSplit, other: next})
			body := c.add(&e.parts[0], at)
			c.g.nodes[at].next = body
		}
		for i := e.min; i < e.max && c.steps <= grammarNodes; i++ {
			at = c.node(node{what: nodeSplit, next: c.add(&e.parts[0], at), other: next})
		}
		for i := 0; i < e.min && c.steps <= grammarNodes; i++ {
			at = c.add(&e.parts[0], at)
		}
		return at
	}
	return next
}

func (c *compiler) kinds(e *expr) []bool {
	kinds, ok := c.known[e]
	if !ok {
		c.cells += len(c.g.edges)
		kinds = make([]bool, len(c.g.edges))
		for _, x := range e.set {
			for i := c.g.search(x.low); int(i) < len(kinds) && c.g.edges[i] <= x.high; i++ {
				kinds[i] = c.g.edges[i] != surrogateLow // an edge follows theirs, so no other character is in this kind
			}
		}
		c.known[e] = kinds
	}
	return kinds
}

// leftRecursion looks for a rule that can start with itself: there would be no end to following it.
func (g *grammar) leftRecursion() error {
	empty := make([]bool, len(g.start)) // the rules that can match nothing
	// walk goes from a rule's start to all it can reach without a character.
	walk := func(rule int, call func(rule int)) (ends bool) {
		seen, todo := map[int32]bool{}, []int32{g.start[rule]}
		for len(todo) > 0 {
			at := todo[len(todo)-1]
			todo = todo[:len(todo)-1]
			if seen[at] {
				continue
			}
			seen[at] = true
			switch n := g.nodes[at]; n.what {
			case nodeEnd:
				ends = true
			case nodeSplit:
				todo = append(todo, n.next, n.other)
			case nodeCall:
				call(int(n.other))
				if empty[n.other] {
					todo = append(todo, n.next)
				}
			}
		}
		return ends
	}
	callers := make([][]int, len(g.start))
	todo := make([]int, len(g.start))
	for i := range todo {
		todo[i] = i
	}
	for len(todo) > 0 { // each rule once, and again when one it starts with turns out empty
		rule := todo[0]
		todo = todo[1:]
		if empty[rule] {
			continue
		}
		if empty[rule] = walk(rule, func(to int) {
			if !slices.Contains(callers[to], rule) {
				callers[to] = append(callers[to], rule)
			}
		}); empty[rule] {
			todo = append(todo, callers[rule]...)
		}
	}
	state := make([]byte, len(g.start)) // 1: being visited, 2: done
	var visit func(rule int) error
	visit = func(rule int) (err error) {
		if state[rule] == 1 {
			return fmt.Errorf("the rule %q can start with itself", g.names[rule])
		}
		if state[rule] == 2 {
			return nil
		}
		state[rule] = 1
		walk(rule, func(to int) {
			if err == nil {
				err = visit(to)
			}
		})
		state[rule] = 2
		return err
	}
	for i := range g.start {
		if err := visit(i); err != nil {
			return err
		}
	}
	return nil
}

// matcher follows a text through a grammar. It makes the states it comes to as it goes, and keeps them.
type matcher struct {
	g      *grammar
	states []matchState
	byKey  map[string]int32 // the states, by their places
	places []place
	at     map[place]int32
	cells  int
	err    error // the grammar takes too much room
}

// place is a node, and the place to go back to when its rule ends: 0 for the root's.
type place struct{ node, back int32 }

type matchState struct {
	places []int32 // where the next character can be
	ends   bool    // the text can end here
	next   []int32 // the state after a character of each kind: 0 when not known yet, or dead
}

const dead = -1

// cursor is where a text has come to. It can end inside a character, as a token can.
type cursor struct {
	state int32
	bits  rune // of the unfinished character
	need  int8 // how many bytes it lacks
	width int8
}

func newMatcher(g *grammar) (*matcher, cursor) {
	m := &matcher{g: g, byKey: map[string]int32{}, states: make([]matchState, 1), places: make([]place, 1), at: map[place]int32{}}
	return m, cursor{state: m.state(func(reach func(place)) { reach(place{g.start[g.root], 0}) })}
}

// state gives the state of the places that can be reached from some without a character.
func (m *matcher) state(from func(reach func(place))) int32 {
	var s matchState
	seen := map[place]bool{}
	var todo []place
	from(func(p place) { todo = append(todo, p) })
	for len(todo) > 0 {
		p := todo[len(todo)-1]
		todo = todo[:len(todo)-1]
		if seen[p] {
			continue
		}
		seen[p] = true
		if m.cells += 4; m.cells > matcherCells {
			m.err = errors.New("the grammar can be followed in too many ways")
			return dead
		}
		switch n := &m.g.nodes[p.node]; n.what {
		case nodeSet:
			s.places = append(s.places, m.place(p))
		case nodeSplit:
			todo = append(todo, place{n.next, p.back}, place{n.other, p.back})
		case nodeCall:
			back := p.back
			if m.g.nodes[n.next].what != nodeEnd { // otherwise there is nothing to come back for
				back = m.place(place{n.next, p.back})
			}
			todo = append(todo, place{m.g.start[n.other], back})
		case nodeEnd:
			if p.back == 0 {
				s.ends = true
			} else {
				todo = append(todo, m.places[p.back])
			}
		}
	}
	if len(s.places) == 0 && !s.ends {
		return dead
	}
	slices.Sort(s.places)
	key := make([]byte, 1, 1+4*len(s.places))
	if s.ends {
		key[0] = 1
	}
	for _, p := range s.places {
		key = binary.LittleEndian.AppendUint32(key, uint32(p))
	}
	id, ok := m.byKey[string(key)]
	if !ok {
		id = int32(len(m.states))
		s.next = make([]int32, len(m.g.edges))
		m.cells += len(s.next)
		m.byKey[string(key)], m.states = id, append(m.states, s)
	}
	return id
}

func (m *matcher) place(p place) int32 {
	i, ok := m.at[p]
	if !ok {
		i = int32(len(m.places))
		m.at[p], m.places = i, append(m.places, p)
	}
	return i
}

// after gives the state after a character of a kind.
func (m *matcher) after(state, kind int32) int32 {
	s := &m.states[state]
	if s.next[kind] == 0 {
		next := m.state(func(reach func(place)) {
			for _, i := range s.places {
				p := m.places[i]
				if n := &m.g.nodes[p.node]; n.kinds[kind] {
					reach(place{n.next, p.back})
				}
			}
		})
		m.states[state].next[kind] = next
	}
	return m.states[state].next[kind]
}

// advance follows more of the text, and tells whether the grammar allows it.
func (m *matcher) advance(c cursor, s string) (cursor, bool) {
	for i := range len(s) {
		b := s[i]
		switch {
		case c.need > 0 && b&0xC0 == 0x80:
			c.bits, c.need = c.bits<<6|rune(b&0x3F), c.need-1
		case c.need > 0:
			return c, false
		case b < utf8.RuneSelf:
			if c.state = m.after(c.state, m.g.ascii[b]); c.state == dead {
				return c, false
			}
			continue
		case b >= 0xC2 && b < 0xE0:
			c.bits, c.need, c.width = rune(b&0x1F), 1, 2
		case b >= 0xE0 && b < 0xF0:
			c.bits, c.need, c.width = rune(b&0x0F), 2, 3
		case b >= 0xF0 && b < 0xF5:
			c.bits, c.need, c.width = rune(b&0x07), 3, 4
		default:
			return c, false
		}
		// The characters that start with these bytes.
		low := c.bits << (6 * c.need)
		high := min(low|(1<<(6*c.need)-1), utf8.MaxRune)
		low = max(low, [...]rune{2: 0x80, 3: 0x800, 4: 0x10000}[c.width])
		if low > high {
			return c, false
		}
		if c.need == 0 {
			if c.state = m.after(c.state, m.g.kind(low)); c.state == dead {
				return c, false
			}
			c.bits, c.width = 0, 0
			continue
		}
		live := false
		for kind := m.g.kind(low); !live && int(kind) < len(m.g.edges) && m.g.edges[kind] <= high; kind++ {
			live = m.after(c.state, kind) != dead
		}
		if !live {
			return c, false
		}
	}
	return c, true
}

// ends tells whether the text can end at c.
func (m *matcher) ends(c cursor) bool { return c.need == 0 && m.states[c.state].ends }

// done tells whether it can only end there.
func (m *matcher) done(c cursor) bool { return m.ends(c) && len(m.states[c.state].places) == 0 }

// constraint holds a reply to a grammar, token by token.
type constraint struct {
	t     *tokenizer
	m     *matcher
	at    cursor
	first [256]bool // the bytes that a token can start with here
}

func (t *tokenizer) constrain(g *grammar) *constraint {
	c := &constraint{t: t}
	c.m, c.at = newMatcher(g)
	c.look()
	return c
}

func (c *constraint) look() {
	for b := range c.first {
		_, c.first[b] = c.m.advance(c.at, string([]byte{byte(b)}))
	}
}

// allows tells whether a token can come next. Of the control tokens, only those that end a reply can.
func (c *constraint) allows(id int) bool {
	if id >= len(c.t.pieces) {
		return c.t.ending(id) && c.m.ends(c.at)
	}
	s := c.t.pieces[id]
	if !c.first[s[0]] {
		return false
	}
	_, ok := c.m.advance(c.at, s)
	return ok
}

// add takes the token that was chosen, which has to be allowed.
func (c *constraint) add(id int) {
	if id < len(c.t.pieces) {
		c.at, _ = c.m.advance(c.at, c.t.pieces[id])
		c.look()
	}
}
