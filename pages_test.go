package main

import (
	"slices"
	"testing"
)

func TestPageTable(t *testing.T) {
	p := newPageTable(4*pageTokens+5, 2) // a last page that isn't whole is no page
	check := func(when string, holds int, table []int32, placed ...int) {
		t.Helper()
		if p.holds() != holds || !slices.Equal(p.table[:p.pages], table) || p.copies[0].placed != placed[0] || p.copies[1].placed != placed[1] {
			t.Errorf("%s: holds %d in %v, and the cards have %+v", when, p.holds(), p.table[:p.pages], p.copies)
		}
	}
	check("at first", 0, nil, 0, 0)
	p.place(0, []int32{7, 3, 9})
	check("with three pages", 3*pageTokens, []int32{7, 3, 9}, 0, 0)
	p.copies[0].placed, p.copies[1].placed = 3, 1 // as after an upload to each, at different times
	if _, err := p.upload(0); err != nil {
		t.Errorf("nothing is new, and still: %v", err)
	}
	p.place(2, []int32{5, 1})
	check("with others from the third on", 4*pageTokens, []int32{7, 3, 5, 1}, 2, 1)
	p.place(1, nil)
	check("with all but one taken", pageTokens, []int32{7}, 1, 1)
	p.placeAll()
	check("alone", 4*pageTokens, []int32{0, 1, 2, 3}, 0, 0)

	p = newPageTable(2*pageTokens, 1)
	p.size -= 10 // the size limits it, not the pages
	p.placeAll()
	if p.holds() != 2*pageTokens-10 {
		t.Errorf("holds %d", p.holds())
	}
}
