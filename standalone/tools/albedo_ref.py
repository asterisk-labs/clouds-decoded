"""Generate and compare Python albedo references and NumPy RNG draws."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from compare import bit_differ


def rng() -> None:
    g = np.random.default_rng(42)
    print("raw", *[int(v) for v in g.bit_generator.random_raw(3)])
    for pop in (60000, 2_000_000, 10_000_000, 37_000_000):
        g = np.random.default_rng(42)
        idx = g.choice(pop, 50000, replace=False)
        first = g.integers(50000)
        print(f"choice {pop}: head {idx[:4].tolist()} tail {idx[-4:].tolist()} sum {int(idx.sum())} first {int(first)}")
    g = np.random.default_rng(42)
    print("integers", [int(g.integers(n)) for n in (1, 2, 3, 1000, 2**31 - 1, 2**32 - 1, 2**32, 2**40)])


def nodata_wedge(a: np.ndarray, res: int) -> None:
    """DN = 0 where 5 x < 25000 + y (metres from the upper-left corner), as test_albedo."""
    r, c = np.ogrid[: a.shape[0], : a.shape[1]]
    a[5 * (c.astype(np.int64) * res) < 25000 + r.astype(np.int64) * res] = 0


def ref(golden: str, out: str, nodata_test: bool, all_cloud: bool) -> None:
    from rasterio.crs import CRS
    from rasterio.transform import Affine

    from clouds_decoded.constants import BAND_RESOLUTIONS, BANDS
    from clouds_decoded.data import BandDict, CloudMaskData, Sentinel2Scene
    from clouds_decoded.modules.albedo_estimator import processor as proc
    from clouds_decoded.modules.albedo_estimator.config import AlbedoEstimatorConfig
    from scipy.ndimage import maximum_filter

    os.makedirs(out, exist_ok=True)
    with open(f"{golden}/meta.json") as f:
        meta = json.load(f)
    bd = BandDict()
    for b in BANDS:
        a = np.load(f"{golden}/bands/{b}.npy")
        if nodata_test:
            nodata_wedge(a, BAND_RESOLUTIONS[b])
        bd[b] = a
    sc = Sentinel2Scene()
    object.__setattr__(sc, "bands", bd)
    sc.transform = Affine(*meta["transform"])
    sc.crs = CRS.from_epsg(meta["epsg"])
    sc.quantification_value = float(meta["quantification_value"])
    sc.radio_add_offset = {k: float(v) for k, v in (meta["radio_add_offset"] or {}).items()}
    # The data-driven fallback reads MTD_TL.xml, the B02 detector footprint and the sensing time.
    sc.scene_directory = Path(meta["safe"])
    sc.footprints = {"B02": np.load(f"{golden}/footprints/B02.npy")}
    sc.sensing_time = datetime.fromisoformat(meta["sensing_time"])

    m = np.load(f"{golden}/outputs/cloud_mask.npy")
    if all_cloud:
        m[:] = 1
    t = sc.transform
    raw = CloudMaskData(data=m, transform=Affine(15.0, 0, t.c, 0, -15.0, t.f), crs=sc.crs)
    mask = raw.to_binary(positive_classes=[1, 2, 3], threshold=0.5)  # as full_workflow

    # Record what the processor samples and averages.
    rec = {}
    fps = proc.farthest_point_sample

    def fps_rec(*args, **kw):
        r, c = fps(*args, **kw)
        rec["rows"], rec["cols"] = r, c
        return r, c

    means = []
    wm = proc.AlbedoEstimator._windowed_mean_at_points

    def wm_rec(*args, **kw):
        v = wm(*args, **kw)
        means.append(v)
        return v

    proc.farthest_point_sample = fps_rec
    proc.AlbedoEstimator._windowed_mean_at_points = staticmethod(wm_rec)
    cfg = AlbedoEstimatorConfig()
    est = proc.AlbedoEstimator(cfg)
    res = est.process(sc, cloud_mask=mask)
    proc.farthest_point_sample = fps
    proc.AlbedoEstimator._windowed_mean_at_points = staticmethod(wm)
    md = res.metadata
    print(f"method {md.method} clear_fraction {md.clear_fraction!r} n_training_samples {md.n_training_samples}"
          f" fallback {md.fallback_used} bands {md.band_names}")
    np.save(f"{out}/albedo.npy", res.data.astype(np.float32))

    # Intermediates (same steps as _fit_idw and farthest_point_sample).
    ref_band = np.asarray(sc.bands["B02"].data)
    h, w = ref_band.shape
    clear = est._extract_clear_mask(mask, h, w)
    clear &= ref_band != 0
    n_clear = int(clear.sum())
    scene_res = abs(sc.transform.a)
    window_px = max(1, int(cfg.window_m / scene_res))
    margin = window_px // 2
    dil = max(0, int(cfg.idw_cloud_mask_dilation_m / scene_res))
    cand = clear.copy()
    if dil > 0:
        cand &= ~maximum_filter((~clear).view(np.uint8), size=2 * dil + 1).astype(bool)
    if margin > 0:
        cand[:margin, :] = False
        cand[-margin:, :] = False
        cand[:, :margin] = False
        cand[:, -margin:] = False
    n_avail = int(cand.sum())
    ranks, first = None, -1
    if n_avail > cfg.max_samples:
        g = np.random.default_rng(42)
        max_cand = max(cfg.max_samples * 50, 10_000)
        if n_avail > max_cand:
            ranks = g.choice(n_avail, max_cand, replace=False)
            first = int(g.integers(max_cand))
        else:
            first = int(g.integers(n_avail))
    names = sorted(sc.bands.keys())
    sc_vals = []
    for name, v in zip(names, means):
        off = sc.radio_add_offset.get(name, 0.0)
        sc_vals.append((v + off) / sc.quantification_value)
    values = np.array(sc_vals, dtype=np.float64) if sc_vals else np.zeros((13, 0))
    n_valid = int(np.isfinite(values).all(axis=0).sum()) if values.size else 0
    with open(f"{out}/albedo_dbg_scalars.txt", "w") as f:
        f.write(f"n_clear {n_clear}\nn_nodata {int((ref_band == 0).sum())}\n")
        f.write(f"clear_fraction {n_clear / clear.size!r}\nn_available {n_avail}\nfirst_idx {first}\n")
        f.write(f"n_valid {n_valid}\nmethod {md.method}\n")
    if ranks is not None:
        np.save(f"{out}/albedo_dbg_ranks.npy", ranks.astype(np.int32))
    if "rows" in rec:
        np.save(f"{out}/albedo_dbg_rows.npy", np.asarray(rec["rows"]).astype(np.int32))
        np.save(f"{out}/albedo_dbg_cols.npy", np.asarray(rec["cols"]).astype(np.int32))
        np.save(f"{out}/albedo_dbg_values.npy", values)
    with open(f"{out}/albedo_dbg_scalars.txt") as f:
        print(f.read())


def scalars(path: str) -> dict:
    d = {}
    with open(path) as f:
        for line in f:
            k, v = line.split(maxsplit=1)
            d[k] = v.strip()
    return d


def same_scalar(x: str, y: str | None) -> bool:
    """Numbers compare by value (Python writes 0.0 where C++ writes 0), the rest as text."""
    try:
        return float(x) == float(y)
    except (TypeError, ValueError):
        return x == y


def cmp(ref_dir: str, out_dir: str) -> int:
    """Bit-exact except the data-driven means, where TensorRT and torch GEMMs round differently."""
    diffs = []
    a, b = scalars(f"{ref_dir}/albedo_dbg_scalars.txt"), scalars(f"{out_dir}/albedo_dbg_scalars.txt")
    max_ulp = 8 if a.get("method") == "datadriven" else 0
    for k in a:
        ok = same_scalar(a[k], b.get(k))
        print(f"{k:15s} ref {a[k]:>24s}  ours {b.get(k, '-'):>24s}  {'ok' if ok else 'DIFF'}")
        if not ok:
            diffs.append(k)
    for name in ("ranks", "rows", "cols", "values"):
        p, q = f"{ref_dir}/albedo_dbg_{name}.npy", f"{out_dir}/albedo_dbg_{name}.npy"
        if os.path.exists(p) != os.path.exists(q):
            print(f"{name:15s} DIFF: missing in {'ref' if not os.path.exists(p) else 'ours'}")
            diffs.append(name)
        elif os.path.exists(p):
            x, y = np.load(p), np.load(q)
            differ = bit_differ(x, y) if x.shape == y.shape else np.ones(1, bool)
            eq = not differ.any()
            first = int(np.argmax(differ)) if x.shape == y.shape else -1
            print(f"{name:15s} {x.shape} vs {y.shape}: {'identical' if eq else f'DIFF (first at {first})'}")
            if not eq:
                diffs.append(name)
    x, y = np.load(f"{ref_dir}/albedo.npy"), np.load(f"{out_dir}/albedo.npy")
    if x.shape != y.shape:
        sys.exit(f"albedo shape {x.shape} vs {y.shape}")
    for i in range(x.shape[0]):
        rn, gn = np.isnan(x[i]), np.isnan(y[i])
        f = ~rn & ~gn
        d = np.abs(x[i][f].astype(np.float64) - y[i][f])
        print(f"band {i:2d}: NaN equal {np.mean(rn == gn) * 100:.4f}% | identical {np.mean(x[i][f] == y[i][f]) * 100:.2f}%"
              f" | |diff| median {np.median(d) if d.size else 0:.3g} p99 {np.percentile(d, 99) if d.size else 0:.3g}"
              f" max {d.max() if d.size else 0:.3g} | median ref {np.median(x[i][f]) if f.any() else np.nan:.4g}")
        if max_ulp:
            if (rn != gn).any() or (d > max_ulp * np.spacing(np.abs(x[i][f]))).any():
                diffs.append(f"band {i}")
        elif bit_differ(x[i], y[i]).any():
            diffs.append(f"band {i}")
    print(f"{'FAIL' if diffs else 'PASS'} albedo cmp {out_dir}: "
          f"{'DIFF in ' + ', '.join(diffs) if diffs else f'albedo within {max_ulp} ULP' if max_ulp else 'scalars, samples and albedo bit-exact'}")
    return 1 if diffs else 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "rng":
        rng()
    elif len(sys.argv) >= 4 and sys.argv[1] == "ref":
        ref(sys.argv[2], sys.argv[3], "--nodata-test" in sys.argv[4:], "--all-cloud" in sys.argv[4:])
    elif len(sys.argv) >= 4 and sys.argv[1] == "cmp":
        return cmp(sys.argv[2], sys.argv[3])
    else:
        sys.exit("usage: albedo_ref.py rng | ref GOLDEN_DIR REF_DIR [--nodata-test] [--all-cloud] | cmp REF_DIR OUT_DIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
