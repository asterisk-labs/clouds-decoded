#!/usr/bin/env bash
# Copy and build standalone/ in a named work directory on the A100 server.
set -euo pipefail
NAME=${1:?usage: remote.sh <name> [targets...]}
shift
if [[ ! $NAME =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "work name must contain only letters, digits, underscores or hyphens" >&2
  exit 2
fi
HOST=${CD_HOST:?set CD_HOST to the ssh host of the A100 server}
HERE=$(cd "$(dirname "$0")/.." && pwd)
ssh "$HOST" "mkdir -p cd-standalone/work/$NAME"
rsync -a --delete --exclude build/ --exclude out/ "$HERE/" "$HOST:cd-standalone/work/$NAME/"
TARGETS=""
for t in "$@"; do
  if [[ ! $t =~ ^[A-Za-z0-9_.-]+$ ]]; then
    echo "invalid CMake target: $t" >&2
    exit 2
  fi
  TARGETS="$TARGETS --target $t"
done
ssh "$HOST" "source ~/cd-standalone/work/$NAME/scripts/env.sh && cd ~/cd-standalone/work/$NAME && \
  { cmake -S . -B build \$CD_CMAKE_ARGS > configure.log 2>&1 || { tail -40 configure.log; exit 1; }; } && \
  nice -n 5 cmake --build build -j 32 $TARGETS > build.log 2>&1; rc=\$?; \
  grep -E 'error|warning:' build.log | head -60; tail -3 build.log; exit \$rc"
