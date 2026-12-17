"""Compare refocused bands and features with a Python props dump; all of them are bit-exact today."""
import os
import sys

import numpy as np

from compare import bit_differ

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
FEATURES = BANDS + [f"alb_{b}" for b in BANDS] + ["sza", "shading", "height", "mu", "phi"]


def main() -> int:
    ref_dir, ours_dir = sys.argv[1], sys.argv[2]
    diffs, checked = [], "refocused bands"
    ours = np.load(f"{ours_dir}/refocused.npy")
    for i, b in enumerate(BANDS):
        ref = np.load(f"{ref_dir}/refocused/{b}.npy")
        d = ours[i].astype(np.int32) - ref.astype(np.int32)
        nz = np.count_nonzero(d)
        print(f"refocused {b}: identical {100 - 100 * nz / d.size:.4f}%  differing {nz}"
              f"  max |dDN| {np.abs(d).max()}  mean DN {ref.mean():.1f}")
        if nz:
            diffs.append(f"refocused {b}")
    if not os.path.exists(f"{ours_dir}/features.npy"):
        diffs.append("features (no features.npy; run test_props with --dump-features)")
    else:
        checked += " and features"
        x = np.load(f"{ours_dir}/features.npy")
        idx = np.load(f"{ours_dir}/feature_index.npy")
        ref_x = np.load(f"{ref_dir}/features.npy", mmap_mode="r")
        h = np.load(f"{ref_dir}/properties.npy", mmap_mode="r")[0]
        valid = np.flatnonzero(~np.isnan(h.reshape(-1)))
        same_set = np.array_equal(np.sort(idx), valid)
        print(f"inverted pixels: ours {idx.size}, Python {valid.size}, same set {same_set}")
        if not same_set:
            diffs.append("inverted pixels")
        rx = np.asarray(ref_x[idx])
        for j, name in enumerate(FEATURES):
            d = np.abs(x[:, j].astype(np.float64) - rx[:, j])
            print(f"feature {j:2d} {name:8s}: identical {np.mean(d == 0) * 100:.4f}%  max |diff| {d.max():.3g}")
            if bit_differ(x[:, j], rx[:, j]).any():
                diffs.append(f"feature {name}")
    print(f"{'FAIL' if diffs else 'PASS'} props compare {ours_dir}: "
          f"{'DIFF in ' + ', '.join(diffs) if diffs else checked + ' bit-exact'}")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
