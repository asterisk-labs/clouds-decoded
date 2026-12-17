# clouds-decoded-rt

C++/CUDA version of `clouds-decoded full-workflow`: a Sentinel-2 L1C `.SAFE`
goes in and the same four GeoTIFFs come out (cloud mask, cloud height,
albedo, cloud properties). nvImageCodec decodes JPEG2000 on the GPU; the image
stages use CUDA, and the four networks run as TensorRT engines.

Below 5 % clear sky, albedo runs Python's default data-driven fallback: an MLP
on the pixel geometry, averaged to one value per band. As in Python without
cfgrib, its wind features are 0; albedo.tif then lists the bands in
`kBandNames` order, as Python writes it.

As in Python, pixels outside the swath (B02 DN 0) are not masked out of the
cloud mask, height and properties; only albedo excludes them.

The build targets NVIDIA A100 and L4 (sm_80 and sm_89, TensorRT 10.9, CUDA
12.8); pass `-DCMAKE_CUDA_ARCHITECTURES` for other GPUs. At run time it needs
the NVIDIA driver and the shared libraries listed below.

## Layout

```
include/cd/     shared types (Scene, DeviceBuffer, rasters) and stage entry points
src/common/     scene helpers, TensorRT wrapper, test-only .npy and reference loaders
src/io/         .SAFE reader (XML + GPU JPEG2000 decode), GeoTIFF writer
src/mask/       SegFormer cloud mask
src/height/     cloud height emulator
src/albedo/     surface albedo (IDW over clear pixels, data-driven MLP fallback)
src/props/      refocus (parallax correction) and refl2prop inversion
src/main.cpp    the clouds-decoded-rt executable
tests/          one test per stage, compared against the Python outputs
tools/          ONNX export, engine build, reference dump, comparison
scripts/        remote build and checks on the A100 server
```

## Build (A100 server)

The toolchain lives in `~/cd-standalone` on the A100 server:

- `cuda/`: CUDA 12.8 redistributables (nvcc, cudart, cccl) from
  developer.download.nvidia.com/compute/cuda/redist, with `lib64 -> lib`.
- `toolchain/`: a Python venv with `tensorrt-cu12==10.9.0.34`,
  `nvidia-nvimgcodec-cu12==0.10.1.*` and `nvidia-nvjpeg2k-cu12` (shared
  libraries and nvImageCodec / nvJPEG2000 headers).
- `trt-oss/include`: TensorRT 10.9.0 headers (github.com/NVIDIA/TensorRT, tag v10.9.0).

From a checkout on another machine, `CD_HOST=<ssh host> scripts/remote.sh NAME [targets]`
copies this directory to `~/cd-standalone/work/NAME` on the server and builds it there.

## Engines

```
python tools/export_onnx.py onnx/ [names]          # needs the clouds_decoded package
python tools/build_engines.py onnx/ engines/ [names]
```

The names are cloud_mask, height_emulator, refl2prop and albedo_datadriven;
all four by default.

Plans are specific to the GPU model and the TensorRT version.

## Run

```
source scripts/env.sh
build/clouds-decoded-rt --engines $CD_ENGINES --out out/ $CD_SAFE
```

Each scene writes its four GeoTIFFs to `out/<scene>/`. With `--skip-done`,
scenes that already have all four are skipped, so an interrupted batch can be
rerun as is.

## Tests

`tools/dump_golden.py` writes the reference data (raw bands, detector maps,
metadata and the Python outputs) for one scene. Each `test_<stage>` runs one
stage on that data and `tools/compare.py` compares the result with Python.
`tools/albedo_datadriven_dump.py` saves each step of the data-driven albedo
fallback (angle grids, features, predictions, band means) for comparison
with the arrays `test_albedo` writes when the fallback runs.

`scripts/check_all.sh` runs every stage test and then the executable on the
reference scene plus `$CD_EXTRA_SCENES` (a partial swath tile and a nearly
clear tile), comparing each with its Python outputs. Floats must match the
Python NaN pattern on 99.9 % of pixels and stay within a p99 limit per band.
