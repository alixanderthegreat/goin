#!/bin/sh
# Builds what a release holds: goin for Linux on x86-64, with the licenses, and its checksum.
#   scripts/release.sh v0.1.0 [COMMIT]      COMMIT defaults to HEAD
# It writes to dist/, and publishes nothing. The same commit and Go give the same bytes.
set -eu
cd "$(dirname "$0")/.."
version=$1
case $version in v[0-9]*.[0-9]*.[0-9]*) ;; *) echo "release: $version isn't like v0.1.0" >&2; exit 2 ;; esac
commit=$(git rev-parse --verify "${2:-HEAD}^{commit}")
name=goin-$version-linux-amd64
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/src" "$tmp/$name"
git archive "$commit" | tar -x -C "$tmp/src"
# -buildvcs=false: the archive is no checkout, and the version says which commit it is.
(cd "$tmp/src" && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 GOAMD64=v1 GOFLAGS= \
	go build -trimpath -buildvcs=false -ldflags "-s -w -X main.commit=$version+$(echo "$commit" | cut -c1-9)" -o "$tmp/$name/goin" .)
for f in README.md NOTICE LICENSE LICENSE-goinfer LICENSE-transformers LICENSE-basalt LICENSE-sushi; do cp "$tmp/src/$f" "$tmp/$name/"; done
mkdir -p dist
tar -C "$tmp" --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$(git show -s --format=%ct "$commit")" -cf - "$name" | gzip -n -9 >"dist/$name.tar.gz"
(cd dist && sha256sum "$name.tar.gz" >"$name.tar.gz.sha256" && cat "$name.tar.gz.sha256")
