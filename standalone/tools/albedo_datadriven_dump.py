"""Dump the steps of Python's data-driven albedo fallback and compare them with test_albedo."""
import os
import sys

import numpy as np


def dump(safe: str, out: str) -> None:
    import torch

    from clouds_decoded.data import Sentinel2Scene
    from clouds_decoded.modules.albedo_estimator.datadriven.config import AlbedoModelConfig
    from clouds_decoded.modules.albedo_estimator.datadriven.dataset import engineer_features
    from clouds_decoded.modules.albedo_estimator.datadriven.processor import DataDrivenAlbedoEstimator

    os.makedirs(out, exist_ok=True)
    sc = Sentinel2Scene()
    sc.read(safe, bands=["B02"])  # the fallback reads only B02 and its detector footprint
    est = DataDrivenAlbedoEstimator(AlbedoModelConfig())

    # The steps of DataDrivenAlbedoEstimator.process with its defaults.
    h, w, tr = est._compute_output_grid(sc, 300)
    df = est._build_feature_grid(sc, h, w, tr, None)
    feats = engineer_features(df)
    with torch.no_grad():
        pred = np.concatenate([est.model(torch.from_numpy(feats[i:i + 32768]).to(est.device)).cpu().numpy()
                               for i in range(0, len(feats), 32768)])
    alb = np.clip(pred.reshape(h, w, 13), 0.0, None).transpose(2, 0, 1).astype(np.float32)
    from skimage.transform import resize
    nodata = resize((sc.get_band("B02", reflectance=False) == 0).astype(np.float32), (h, w),
                    order=0, preserve_range=True) > 0.5
    alb[:, nodata] = np.nan
    means = np.full(13, np.nan, np.float32)
    for b in range(13):
        valid = alb[b][np.isfinite(alb[b])]
        if valid.size:
            means[b] = valid.mean()
            alb[b] = np.where(np.isfinite(alb[b]), means[b], np.nan)

    ref = est.process(sc).data
    same = np.array_equal(ref, alb, equal_nan=True)
    print(f"steps reproduce process(): {same}; grid {h} x {w}; valid pixels {int((~nodata).sum())}")
    print("means", " ".join(f"{m:.9g}" for m in means))

    pix = np.flatnonzero(~nodata.ravel()).astype(np.int32)
    sz, sa = sc._get_sun_angle_grids(sc.scene_directory)
    vz, va = sc._get_view_angle_grids(sc.scene_directory)
    np.save(f"{out}/albedo_dd_grids.npy", np.stack([sz, sa, vz, va]).astype(np.float64))
    np.save(f"{out}/albedo_dd_pixels.npy", pix)
    np.save(f"{out}/albedo_dd_lat_lon.npy", np.column_stack([df["latitude"].values, df["longitude"].values])[pix])
    cols = ("sun_zenith", "sun_azimuth", "view_zenith", "view_azimuth")
    np.save(f"{out}/albedo_dd_angles.npy", np.column_stack([df[c].values for c in cols]).astype(np.float32)[pix])
    np.save(f"{out}/albedo_dd_features.npy", feats[pix])
    np.save(f"{out}/albedo_dd_pred.npy", pred[pix])
    np.save(f"{out}/albedo_dd_means.npy", means)
    np.save(f"{out}/albedo.npy", ref)


def ulps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a.astype(np.float32).view(np.int32).astype(np.int64) - b.astype(np.float32).view(np.int32))


def cmp(ref_dir: str, out_dir: str) -> int:
    """Grids, angles and features are bit-exact; the MLP and its means differ by GEMM rounding."""
    fails = []

    def load(d, name):
        p = f"{d}/albedo_dd_{name}.npy"
        if not os.path.exists(p):
            sys.exit(f"missing {p}")
        return np.load(p)

    def check(name, ok):
        if not ok:
            fails.append(name)

    rp, op = load(ref_dir, "pixels"), load(out_dir, "pixels")
    check("pixels", np.array_equal(rp, op))
    print(f"pixels          {rp.size} vs {op.size}: {'identical' if np.array_equal(rp, op) else 'DIFF'}")
    if not np.array_equal(rp, op):
        print(f"FAIL data-driven cmp {out_dir}: DIFF in pixels")
        return 1
    rg, og = load(ref_dir, "grids"), load(out_dir, "grids")
    for i, name in enumerate(("sun zenith", "sun azimuth", "view zenith", "view azimuth")):
        same = rg[i].view(np.int64) == og[i].view(np.int64)
        check(f"grid {name}", same.all())
        print(f"grid {name:13s} bit-identical {np.mean(same) * 100:.2f}%"
              f"  max |diff| {np.abs(rg[i] - og[i]).max(initial=0):.3g}")
    r, o = load(ref_dir, "lat_lon"), load(out_dir, "lat_lon")
    for i, name in enumerate(("latitude", "longitude")):
        d = np.abs(r[:, i] - o[:, i])
        check(name, (d <= 4 * np.spacing(np.abs(r[:, i]))).all())  # pyproj vs our series, far below float32
        print(f"{name:15s} bit-identical {np.mean(d == 0) * 100:.2f}%  max |diff| {d.max(initial=0):.3g} deg")
    r, o = load(ref_dir, "angles"), load(out_dir, "angles")
    for i, name in enumerate(("sun zenith", "sun azimuth", "view zenith", "view azimuth")):
        u = ulps(r[:, i], o[:, i])
        check(name, not u.any())
        print(f"{name:15s} bit-identical {np.mean(u == 0) * 100:.2f}%  max ulps {u.max(initial=0)}")
    r, o = load(ref_dir, "features"), load(out_dir, "features")
    u = ulps(r, o)
    check("features", not u.any())
    same = [f"{np.mean(u[:, j] == 0) * 100:.2f}" for j in range(r.shape[1])]
    print(f"features        bit-identical % per column: {' '.join(same)}; max ulps {u.max(initial=0)}")
    r, o = load(ref_dir, "pred"), load(out_dir, "pred")
    d = ulps(r, o)
    check("predictions", d.max(initial=0) <= 64)
    print(f"predictions     bit-identical {np.mean(d == 0) * 100:.2f}%  median ulps "
          f"{np.median(d) if d.size else 0:.0f}  max ulps {d.max(initial=0)}")
    # The C++ means from its own predictions, recomputed the way process() does.
    own = np.array([np.ascontiguousarray(np.clip(o[:, b], 0.0, None)).mean() if o.size else np.nan
                    for b in range(13)], np.float32)
    r, o = load(ref_dir, "means"), load(out_dir, "means")
    check("means reduction", np.array_equal(own, o, equal_nan=True))
    check("means", ulps(r, o).max(initial=0) <= 8)
    print(f"means           C++ reduction equals numpy on its predictions: {np.array_equal(own, o, equal_nan=True)}")
    print(f"means           ulps vs Python {ulps(r, o).tolist()}")
    x, y = np.load(f"{ref_dir}/albedo.npy"), np.load(f"{out_dir}/albedo.npy")
    nan_same = np.array_equal(np.isnan(x), np.isnan(y))
    f = np.isfinite(x) & np.isfinite(y)
    u = ulps(x[f], y[f])
    check("albedo", nan_same and u.max(initial=0) <= 8)
    print(f"albedo          NaN pattern equal {nan_same}  bit-identical {np.mean(u == 0) * 100 if u.size else 100:.2f}%"
          f"  max ulps {u.max(initial=0)}")
    print(f"{'FAIL' if fails else 'PASS'} data-driven cmp {out_dir}: "
          f"{'DIFF in ' + ', '.join(fails) if fails else 'grids, angles and features bit-exact, MLP within tolerance'}")
    return 1 if fails else 0


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3])
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "cmp":
        return cmp(sys.argv[2], sys.argv[3])
    sys.exit("usage: albedo_datadriven_dump.py dump SAFE REF_DIR | cmp REF_DIR OUT_DIR")


if __name__ == "__main__":
    sys.exit(main())
