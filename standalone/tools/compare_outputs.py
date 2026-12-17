"""Compare standalone GeoTIFFs with Python full-workflow outputs."""
import sys
from pathlib import Path

import numpy as np
import rasterio

from compare import report

NAMES = ("cloud_mask", "cloud_height", "albedo", "properties")
# Largest accepted p99 of |ours - Python| per band, about three times what the
# reference, swath-edge and nearly clear scenes show. Properties are tau,
# ice_liq_ratio, r_eff_liq, r_eff_ice and uncertainty.
P99 = {"cloud_height": [50.0], "albedo": [0.03] * 13, "properties": [1.5, 0.07, 2.0, 15.0, 0.02]}


def main() -> int:
    ref_dir, got_dir = sys.argv[1], sys.argv[2]
    failed = False
    for name in NAMES:
        ref = Path(ref_dir) / f"{name}.tif"
        got = Path(got_dir) / f"{name}.tif"
        missing = [path for path in (ref, got) if not path.is_file()]
        if missing:
            for path in missing:
                print(f"FAIL {name}: missing {path}")
            failed = True
            continue
        with rasterio.open(ref) as r, rasterio.open(got) as g:
            differences = []
            for field in ("crs", "transform", "shape", "count", "dtypes"):
                if getattr(r, field) != getattr(g, field):
                    differences.append(f"{field}: ref {getattr(r, field)} ours {getattr(g, field)}")
            same_nodata = r.nodata == g.nodata or (
                r.nodata is not None and g.nodata is not None
                and np.isnan(r.nodata) and np.isnan(g.nodata)
            )
            if not same_nodata:
                differences.append(f"nodata: ref {r.nodata} ours {g.nodata}")
            failed |= bool(differences)
            print(f"{'FAIL' if differences else 'PASS'} {name}: {g.count} x {g.shape} {g.dtypes[0]}")
            for difference in differences:
                print(f"   {difference}")
            a, b = r.read(), g.read()
        if a.shape == b.shape:
            for i in range(a.shape[0]):
                limit = P99[name][i] if name in P99 else None
                failed |= not report(a[i], b[i], f"{name} band {i + 1}", p99=limit)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
