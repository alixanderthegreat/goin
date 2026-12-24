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
	const version = "v0.0.0-20261224010511-eaee79ad4b7f"
	checkout := func(changed string) []debug.BuildSetting {
		return []debug.BuildSetting{{Key: "vcs.revision", Value: "def"}, {Key: "vcs.modified", Value: changed}}
	}
	for _, c := range []struct {
		want, version string
		settings      []debug.BuildSetting
	}{
		{"unknown", "", nil},
		{"unknown", "(devel)", nil},
		{version, version, nil}, // go install ...@latest
		{"def", version, checkout("false")},
		{"def+changes", version + "+dirty", checkout("true")},
	} {
		info := &debug.BuildInfo{Main: debug.Module{Version: c.version}, Settings: c.settings}
		if got := noted(info); got != c.want {
			t.Errorf("version %q, noted %v: %q, not %q", c.version, c.settings, got, c.want)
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
