package main

import (
	"encoding/binary"
	"math"
	"os"
	"testing"
	"time"
)

// TestVoiceLockReal compares with what the original made: VOICELOCK is a folder with model/, sample.wav, room.wav and its kept.f32.
func TestVoiceLockReal(t *testing.T) {
	dir := os.Getenv("VOICELOCK")
	if dir == "" {
		t.Skip("VOICELOCK isn't set")
	}
	v, err := loadVoiceLock(dir + "/model")
	if err != nil || v == nil {
		t.Fatal(v, err)
	}
	read := func(name string) []float32 {
		data, err := os.ReadFile(dir + "/" + name)
		if err != nil {
			t.Fatal(err)
		}
		x, err := readWAV(data)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	begin := time.Now()
	voice, err := v.learn(read("sample.wav"))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("the voice took %v", time.Since(begin))
	room := read("room.wav")
	s, got := v.stream(voice), []float32{}
	begin = time.Now()
	slow := time.Duration(0)
	for at := 0; at < len(room); at += 1600 {
		b := time.Now()
		got = append(got, s.add(room[at:min(at+1600, len(room))])...)
		slow = max(slow, time.Since(b))
	}
	t.Logf("%.1f s of sound took %v, the slowest tenth of a second %v", float64(len(room))/soundRate, time.Since(begin), slow)
	data, err := os.ReadFile(dir + "/kept.f32")
	if err != nil {
		t.Fatal(err)
	}
	off, all := 0.0, 0.0
	for i := range got {
		want := float64(math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:])))
		off += (float64(got[i]) - want) * (float64(got[i]) - want)
		all += want * want
	}
	db := 10 * math.Log10(off/all)
	t.Logf("%d samples, the difference is %.1f dB", len(got), db)
	if db > -40 {
		t.Error("it isn't what the original gives")
	}
}
