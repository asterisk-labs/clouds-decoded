#!/usr/bin/env bash
# Run stage and end-to-end parity checks on the A100 server.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
O=out/check
# The Python refocus dump takes minutes and depends only on the golden data, so it is kept.
PROPS_REF=$HOME/cd-standalone/props-ref
rm -rf "$O" && mkdir -p "$O"/{io,mask,height,albedo,props,e2e}
compare_npy() {
  if ! $CD_PY tools/compare.py "$@" 2>&1 | grep -v Warning; then
    failed=1
  fi
}
# NAME CMD...: log to $O/NAME.log; on failure show its tail.
step() {
  "${@:2}" > "$O/$1.log" 2>&1
  local status=$?
  if (( status != 0 )); then
    failed=1
    echo "FAILED $1 ($status)"
    tail -5 "$O/$1.log"
  fi
  return "$status"
}
run() {
  echo "== $1"
  step "$@"
  grep -E '^\[[^]]+\] [0-9.]+ s' "$O/$1.log" | sed "s/^/$1 /" >> "$O/times.txt"
}

failed=0
run io build/test_io "$CD_SAFE" "$CD_GOLDEN" "$O/io"
echo "bit-exact arrays: $(grep -c bit-exact "$O/io.log") of 26 | last line: $(tail -1 "$O/io.log")"
grep -iE "mismatch|differs|FAIL" "$O/io.log" | head -5
if ! (cd tools && $CD_PY io_check_geotiff.py "../$O/io" "$CD_GOLDEN" 2>&1 | grep -v Warning | tail -4); then
  failed=1
fi

run mask build/test_mask "$CD_GOLDEN" "$CD_ENGINES/cloud_mask.plan" "$O/mask"
compare_npy "$CD_GOLDEN/outputs/cloud_mask.npy" "$O/mask/cloud_mask.npy"

run height build/test_height "$CD_GOLDEN" "$CD_ENGINES/height_emulator.plan" "$O/height"
compare_npy --p99 50 "$CD_GOLDEN/outputs/cloud_height.npy" "$O/height/cloud_height.npy"

run albedo build/test_albedo "$CD_GOLDEN" "$O/albedo"
compare_npy --exact "$CD_GOLDEN/outputs/albedo.npy" "$O/albedo/albedo.npy"
if ours=$(build/test_albedo --rng) && numpy=$($CD_PY tools/albedo_ref.py rng) && [[ -n $ours && $ours == "$numpy" ]]; then
  echo "PASS albedo rng: draws match NumPy"
else
  echo "FAILED albedo rng"
  failed=1
fi
for flag in "" --nodata-test --all-cloud; do
  dir=$O/albedo$flag
  [[ -z $flag ]] || step "albedo$flag" build/test_albedo "$CD_GOLDEN" "$dir" "$flag"
  step "albedo$flag-ref" $CD_PY tools/albedo_ref.py ref "$CD_GOLDEN" "$dir/ref" $flag &&
    step "albedo$flag-cmp" $CD_PY tools/albedo_ref.py cmp "$dir/ref" "$dir" && tail -1 "$O/albedo$flag-cmp.log"
done

run props build/test_props "$CD_GOLDEN" "$CD_ENGINES/refl2prop.plan" "$O/props" --dump-features
compare_npy --p99 0.001 "$CD_GOLDEN/outputs/properties.npy" "$O/props/properties.npy"
# Rebuilt when the golden data, the dump tool or the Python package change.
pkg=$($CD_PY -c "import importlib.util; print(importlib.util.find_spec('clouds_decoded').submodule_search_locations[0])")
stamp=$({ cat "$CD_GOLDEN/meta.json" tools/props_dump.py; find "$pkg" -name '*.py' | sort | xargs cat; } | sha256sum | cut -c1-16)
if [[ $(cat "$PROPS_REF/stamp" 2>/dev/null) != "$stamp" ]]; then
  rm -rf "$PROPS_REF"
  step props-dump $CD_PY tools/props_dump.py "$CD_GOLDEN" "$PROPS_REF" && echo "$stamp" > "$PROPS_REF/stamp"
fi
step props-cmp $CD_PY tools/props_compare.py "$PROPS_REF" "$O/props" && tail -1 "$O/props-cmp.log"

safes=("$CD_SAFE") refs=("$CD_PY_OUTPUTS")
for pair in $CD_EXTRA_SCENES; do
  safes+=("${pair%%=*}") refs+=("${pair#*=}")
done
run e2e build/clouds-decoded-rt --engines "$CD_ENGINES" --out "$O/e2e" "${safes[@]}"
for i in "${!safes[@]}"; do
  name=$(basename "${safes[i]}" .SAFE)
  echo "== e2e $name"
  if ! $CD_PY tools/compare_outputs.py "${refs[i]}" "$O/e2e/$name" 2>&1 | grep -v Warning; then
    failed=1
  fi
done
step io-errors bash scripts/check_io_errors.sh && grep -c '^ok' "$O/io-errors.log" | sed 's/^/PASS io errors: /;s/$/ checks/'
exit "$failed"
