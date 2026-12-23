package main

import (
	"encoding/json"
	"net/http"
	"reflect"
	"runtime/debug"
	"testing"
)

func TestBuild(t *testing.T) {
	defer func(was string) { commit = was }(commit)
	commit = "abc"
	if got := build(); got != "abc" {
		t.Errorf("given a commit: %q", got)
	}
	for want, settings := range map[string][]debug.BuildSetting{
		"unknown":     nil,
		"def":         {{Key: "vcs.revision", Value: "def"}, {Key: "vcs.modified", Value: "false"}},
		"def+changes": {{Key: "vcs.revision", Value: "def"}, {Key: "vcs.modified", Value: "true"}},
	} {
		if got := noted(settings); got != want {
			t.Errorf("noted %v: %q", settings, got)
		}
	}
}

// The list says which build answers, and of each model where it came from and which cards it is on.
func TestModelsSayWhatIsLoaded(t *testing.T) {
	defer func(was string) { commit = was }(commit)
	commit = "abc"
	h, s, _, _ := readerServer(t)
	s.origins["near"] = origin{"/models/near", []int{1}}
	resp, err := http.Get(h.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	type model struct {
		ID, Path string
		Cards    []int
	}
	var got struct {
		Build string
		Data  []model
	}
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatal(err)
	}
	if want := []model{{"near", "/models/near", []int{1}}, {ID: "judge"}}; got.Build != "abc" || !reflect.DeepEqual(got.Data, want) {
		t.Errorf("%+v", got)
	}
}
