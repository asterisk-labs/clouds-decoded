#!/usr/bin/env bash
# Check on the A100 server that corrupted copies of the reference scene fail cleanly,
# alone and in a batch with the good scene.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
T=$(mktemp -d /tmp/cd_io_errors.XXXXXX)
trap 'rm -rf "$T"' EXIT
failed=0

# A copy of the reference scene made of symlinks; G is its granule directory.
scene() {
  cp -as "$CD_SAFE" "$T/$1.SAFE"
  G=$(echo "$T/$1.SAFE"/GRANULE/*)
}
# Replaces the link FILE with the output of COMMAND on the original. The
# originals are shared data, so nothing is ever written through a link.
corrupt() {
  local file=$1 src
  src=$(readlink -f "$file")
  rm "$file"
  "${@:2}" "$src" > "$file"
}

scene trunc_band && corrupt "$(echo "$G"/IMG_DATA/*_B03.jp2)" head -c 1000000
scene trunc_xml && corrupt "$G/MTD_TL.xml" head -c 20000
scene bad_epsg && corrupt "$G/MTD_TL.xml" sed 's/<HORIZONTAL_CS_CODE>EPSG:[0-9]*/<HORIZONTAL_CS_CODE>EPSG:3.2644e4/'
scene huge_nrows && corrupt "$G/MTD_TL.xml" sed '0,/<NROWS>/s/<NROWS>[^<]*/<NROWS>1e300/'
scene big_nrows && corrupt "$G/MTD_TL.xml" sed '0,/<NROWS>/s/<NROWS>[^<]*/<NROWS>200000/'
scene no_detfoo && rm "$G"/QI_DATA/*DETFOO_B05.jp2
scene gml_detfoo && rm "$G"/QI_DATA/*DETFOO_B05.jp2 && touch "$G/QI_DATA/MSK_DETFOO_B05.gml"
scene no_granule && rm -r "$T/no_granule.SAFE/GRANULE"
scene no_band && rm "$G"/IMG_DATA/*_B07.jp2
# A valid JP2 of the wrong size: B01 and its footprint in place of B05.
scene wrong_size && for f in IMG_DATA/*_B05.jp2 QI_DATA/*DETFOO_B05.jp2; do
  f=$(echo "$G"/$f)
  src=$(readlink -f "${f/B05/B01}")
  rm "$f" && cp "$src" "$f"
done

run() {  # run OUT SCENE...
  local out=$1
  shift
  build/clouds-decoded-rt --engines "$CD_ENGINES" --out "$out" "$@" > "$out.log" 2>&1
}
fail() {
  echo "FAIL $1"
  grep -v '^\[' "$2" | tail -3
  failed=1
}

# expect NAME TEXT: exit 1, no output, TEXT in an error line.
expect() {
  run "$T/out_$1" "$T/$1.SAFE"
  local status=$? why=""
  (( status == 1 )) || why+=" exit $status;"
  [[ -e $T/out_$1 ]] && why+=" output directory created;"
  grep '^error' "$T/out_$1.log" | grep -qF -- "$2" || why+=" no error line with '$2';"
  if [[ $why ]]; then
    fail "$1:$why" "$T/out_$1.log"
  else
    echo "ok   $1: $2"
  fi
}
expect trunc_band "GPU JPEG2000 decode failed"
expect trunc_xml "MTD_TL.xml: element <VALUES> is not closed"
expect bad_epsg "unexpected HORIZONTAL_CS_CODE EPSG:3.2644e4"
expect huge_nrows "NROWS '1e300' is not an integer in 1..100000"
expect big_nrows "NROWS '200000' is not an integer in 1..100000"
expect no_detfoo "no match for '*DETFOO_B05.jp2'"
expect gml_detfoo "has GML detector footprints (MSK_DETFOO_B05.gml)"
expect no_granule "cannot list $T/no_granule.SAFE/GRANULE"
expect no_band "no match for '*B07.jp2'"
expect wrong_size "has a 1830x1830 grid, expected the 20"

# An output directory that cannot be created fails after the GPU work, writing nothing.
mkdir "$T/ro" && chmod 555 "$T/ro"
build/clouds-decoded-rt --engines "$CD_ENGINES" --out "$T/ro/out" "$CD_SAFE" > "$T/ro.log" 2>&1
status=$?
if (( status != 1 )) || [[ -n $(ls -A "$T/ro") ]] || ! grep '^error' "$T/ro.log" | grep -q "Permission denied"; then
  fail "read-only output: exit $status" "$T/ro.log"
else
  echo "ok   read-only output: Permission denied"
fi

# Failures before and after GPU work must not stop the good scene of a batch.
good=$(basename "$CD_SAFE" .SAFE)
run "$T/batch" "$T/trunc_band.SAFE" "$T/no_granule.SAFE" "$CD_SAFE"
status=$?
outputs=$(cd "$T/batch" 2>/dev/null && find . -type f | sort | tr '\n' ' ')
expected="./$good/albedo.tif ./$good/cloud_height.tif ./$good/cloud_mask.tif ./$good/properties.tif "
if (( status != 1 )) || [[ $outputs != "$expected" ]] || (( $(grep -c '^error in' "$T/batch.log") != 2 )); then
  fail "batch: exit $status, outputs: $outputs" "$T/batch.log"
else
  echo "ok   batch: two scenes failed, $good written"
fi
# The good scene of the batch must be byte-identical to the same scene run alone.
run "$T/solo" "$CD_SAFE"
for f in cloud_mask cloud_height albedo properties; do
  cmp -s "$T/solo/$good/$f.tif" "$T/batch/$good/$f.tif" || fail "batch: $f.tif differs from a run of the scene alone" "$T/solo.log"
done
exit "$failed"
