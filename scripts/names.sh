#!/bin/sh
# Checks one pull request's names: the branch is who/ticket-short-name, the title and the commits
# are Conventional Commits (https://www.conventionalcommits.org/en/v1.0.0/), and the text names the
# ticket. It reads BRANCH, TITLE and BODY from the environment and the commits' subjects, one a line,
# from stdin; it says each name that doesn't fit, and exits 1 when there is one. This file and
# .gitea/workflows/names.yml are the same in every repo.
set -u

types='feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert'
commit="^($types)(\\([a-z0-9][a-z0-9._/-]*\\))?!?: [^ ].*\$"
branch='^[a-z0-9-]+/[0-9]+-[a-z0-9]+(-[a-z0-9]+)*$'
ticket='^(Fixes #[0-9]+|For [A-Za-z0-9_-]+/[A-Za-z0-9._-]+#[0-9]+)\.?$'

bad=0
# fits TEXT PATTERN: the whole of TEXT, which must be one line.
fits() { [ "$(printf '%s\n' "$1" | wc -l)" -eq 1 ] && printf '%s\n' "$1" | grep -Eq "$2"; }
say() { bad=1; printf 'names: %s\n' "$1"; }

fits "${BRANCH:-}" "$branch" ||
	say "branch \"${BRANCH:-}\": want who/ticket-short-name, like gordi/116-conflict-wire"

fits "${TITLE#WIP: }" "$commit" ||
	say "title \"${TITLE:-}\": want type(scope): what, like fix(gateway): a refused caller waits its turn"

printf '%s\n' "${BODY:-}" | tr -d '\r' | grep -Eq "$ticket" ||
	say "text: no line names the ticket: want \"Fixes #116\" or \"For owner/repo#116\" on a line of its own"

n=0
while IFS= read -r subject; do
	n=$((n + 1))
	fits "$subject" "$commit" || say "commit \"$subject\": want type(scope): what"
done
[ "$n" -gt 0 ] || say "no commits were read, so none were checked"

if [ "$bad" -ne 0 ]; then
	printf 'The types: %s. The rules: https://www.conventionalcommits.org/en/v1.0.0/\n' "$(printf %s "$types" | tr '|' ' ')"
	exit 1
fi
printf 'names: all fit (%s commits)\n' "$n"
