package main

import "github.com/alixanderthegreat/goin/cuda"

const pageTokens = 64 // of the kernels' key and value cache

func pagesOf(tokens int) int { return (tokens + pageTokens - 1) / pageTokens }

// pageTable says where in the pool, which all sequences share, a sequence has its keys and values. Every card has a copy, and
// gets what is new in it when the sequence is next in use there.
type pageTable struct {
	size   int     // tokens the sequence may have at most
	table  []int32 // the page of the pool that each pageTokens tokens are in
	pages  int     // how many of the table are set
	copies []tableCopy
}

type tableCopy struct {
	at     cuda.Buf
	placed int // how much of the table is on the card
}

// newPageTable has no pages yet, and no room on the cards for its copies.
func newPageTable(size, cards int) pageTable {
	return pageTable{size: size, table: make([]int32, size/pageTokens), copies: make([]tableCopy, cards)}
}

// place gives the sequence pages of the pool from the page at on, and takes those it had there.
func (p *pageTable) place(at int, pages []int32) {
	p.pages = at + copy(p.table[at:], pages)
	for i := range p.copies {
		p.copies[i].placed = min(p.copies[i].placed, at)
	}
}

// placeAll is for a sequence that has the pool to itself.
func (p *pageTable) placeAll() {
	pages := make([]int32, len(p.table))
	for i := range pages {
		pages[i] = int32(i)
	}
	p.place(0, pages)
}

// holds is how many tokens the sequence has room for.
func (p *pageTable) holds() int { return min(p.pages*pageTokens, p.size) }

// upload brings a card's copy up to date, and gives where it is.
func (p *pageTable) upload(card int) (cuda.Buf, error) {
	c := &p.copies[card]
	if c.placed < p.pages {
		if err := cuda.Upload(c.at+cuda.Buf(4*c.placed), p.table[c.placed:p.pages]); err != nil {
			return 0, err
		}
		c.placed = p.pages
	}
	return c.at, nil
}
