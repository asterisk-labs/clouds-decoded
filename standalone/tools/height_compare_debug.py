"""Compare Python and C++ cloud height intermediates."""
import glob
import os
import sys

import numpy as np


def diff_stats(a, b, sel=None):
    d = np.abs(a.astype(np.float64) - b)
    if sel is not None:
        d = d[sel]
    return f"median {np.median(d):.4g} p99 {np.percentile(d, 99):.4g} max {d.max():.4g}"


def main() -> None:
    py, cpp = sys.argv[1], sys.argv[2]
    wp, wc = np.load(f"{py}/windows.npy"), np.load(f"{cpp}/windows.npy")
    print(f"windows: python {len(wp)}, c++ {len(wc)}, identical lists {wp.shape == wc.shape and (wp == wc).all()}")
    for f in sorted(glob.glob(f"{py}/win_*_x.npy")):
        base = os.path.basename(f)[:-6]
        cf = f"{cpp}/debug/{base}_x.npy"
        if not os.path.exists(cf):
            print(f"{base}: not dumped by c++")
            continue
        xp, xc = np.load(f), np.load(cf)
        exact = np.mean(xp.view(np.int32) == xc.view(np.int32)) * 100
        print(f"{base}: input bit-identical {exact:.4f}%  |diff| {diff_stats(xp, xc)}")
        rp, rc = np.load(f"{py}/{base}_reg.npy"), np.load(f"{cpp}/debug/{base}_reg.npy")
        sp, sc = np.load(f"{py}/{base}_seg.npy"), np.load(f"{cpp}/debug/{base}_seg.npy")
        cloud = sp > 0
        print(f"   seg sign agreement {np.mean((sp > 0) == (sc > 0))*100:.4f}%"
              f" | reg on cloud px: trt vs torch {diff_stats(rp, rc, cloud)}")
        nt = f"{py}/{base}_reg_notf32.npy"
        if os.path.exists(nt):
            rn = np.load(nt)
            print(f"   torch tf32 vs torch fp32 {diff_stats(rp, rn, cloud)}"
                  f" | trt vs torch fp32 {diff_stats(rn, rc, cloud)}")
    hp, hc = np.load(f"{py}/height10.npy"), np.load(f"{cpp}/height10.npy")
    rn, gn = np.isnan(hp), np.isnan(hc)
    both = ~rn & ~gn
    print(f"height10: NaN equal {np.mean(rn == gn)*100:.4f}% (py-only NaN {np.sum(rn & ~gn)},"
          f" c++-only NaN {np.sum(gn & ~rn)}) | {diff_stats(hp[both], hc[both])}")


if __name__ == "__main__":
    main()
