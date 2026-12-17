"""Compare written GeoTIFFs with golden arrays and optional Python outputs."""
import math
import sys

import numpy as np
import rasterio

NAMES = ("cloud_mask", "cloud_height", "albedo", "properties")


def same_nodata(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return (math.isnan(a) and math.isnan(b)) or a == b


def main() -> int:
    out, golden = sys.argv[1], sys.argv[2]
    pyrun = sys.argv[3] if len(sys.argv) > 3 else None
    bad = 0
    for name in NAMES:
        ref = np.load(f"{golden}/outputs/{name}.npy")
        ref3 = ref[None] if ref.ndim == 2 else ref
        with rasterio.open(f"{out}/{name}.tif") as ds:
            got = ds.read()
            prof = ds.profile
            info = dict(crs=ds.crs, transform=ds.transform, nodata=ds.nodata, descriptions=ds.descriptions,
                        interleave=prof.get("interleave"), compress=prof.get("compress"),
                        blocks=ds.block_shapes[0], area=ds.tags().get("AREA_OR_POINT"))
        problems = []
        if got.shape != ref3.shape:
            problems.append(f"shape {got.shape} vs {ref3.shape}")
        elif got.dtype != ref3.dtype:
            problems.append(f"dtype {got.dtype} vs {ref3.dtype}")
        else:
            nbits = got.dtype.itemsize * 8
            view = np.dtype(f"u{got.dtype.itemsize}")
            diff = int(np.count_nonzero(got.view(view) != ref3.view(view)))
            if diff:
                problems.append(f"{diff} values differ (bitwise, {nbits}-bit)")
        if pyrun:
            with rasterio.open(f"{pyrun}/{name}.tif") as py:
                if info["crs"] != py.crs:
                    problems.append(f"crs {info['crs']} vs Python {py.crs}")
                if info["transform"] != py.transform:
                    problems.append(f"transform {tuple(info['transform'])[:6]} vs Python {tuple(py.transform)[:6]}")
                if not same_nodata(info["nodata"], py.nodata):
                    problems.append(f"nodata {info['nodata']} vs Python {py.nodata}")
                if (py.count, py.height, py.width) != got.shape or py.dtypes[0] != str(got.dtype):
                    problems.append("shape/dtype differ from the Python GeoTIFF")
        status = "OK" if not problems else "DIFFERENT: " + "; ".join(problems)
        print(f"{name}: {got.dtype} {got.shape} crs={info['crs']} transform={tuple(info['transform'])[:6]} "
              f"nodata={info['nodata']} {info['compress']} {info['interleave']} blocks={info['blocks']} "
              f"area={info['area']} descriptions={info['descriptions'] if any(info['descriptions']) else None}"
              f" -> {status}")
        bad += bool(problems)
    print("ok" if not bad else f"FAILED ({bad} files)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
