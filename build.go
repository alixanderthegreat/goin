package main

import "runtime/debug"

// commit is the one goin was built from, for a build outside a checkout, where Go can't tell:
// go build -ldflags "-X main.commit=$(git rev-parse HEAD)".
var commit string

// build names the commit of this program: the one it was given, else what Go noted from the checkout, with "+changes" if that had
// any, else "unknown".
func build() string {
	if commit != "" {
		return commit
	}
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown"
	}
	return noted(info.Settings)
}

func noted(settings []debug.BuildSetting) string {
	at, changed := "unknown", ""
	for _, s := range settings {
		switch {
		case s.Key == "vcs.revision":
			at = s.Value
		case s.Key == "vcs.modified" && s.Value == "true":
			changed = "+changes"
		}
	}
	return at + changed
}
