"""Compare a C++ .npy output with the Python reference.

usage: compare.py [--exact | --p99 LIMIT] REF.npy OURS.npy

--exact passes only when every value has the same bits (any NaN matches any NaN).
--p99 also requires the 99th percentile of |ref - ours| to be at most LIMIT, so
a shift of many pixels fails even when the median error stays small.
"""
import sys

import numpy as np


def bit_differ(ref: np.ndarray, got: np.ndarray) -> np.ndarray:
    """True where the bits differ, NaN matching NaN; everywhere if the dtypes differ."""
    if ref.dtype != got.dtype:
        return np.ones(ref.shape, bool)
    u = np.dtype(f"u{ref.dtype.itemsize}")
    differ = np.ascontiguousarray(ref).view(u) != np.ascontiguousarray(got).view(u)
    if np.issubdtype(ref.dtype, np.floating):
        differ &= ~(np.isnan(ref) & np.isnan(got))
    return differ


def report(ref: np.ndarray, got: np.ndarray, label: str, exact: bool = False, p99: float | None = None) -> bool:
    if ref.dtype != got.dtype:
        print(f"FAIL {label}: dtype {got.dtype}, expected {ref.dtype}")
        return False
    n_diff = np.count_nonzero(bit_differ(ref, got)) if exact else 0
    if np.issubdtype(ref.dtype, np.integer):
        same = np.mean(ref == got) * 100
        vals = np.unique(ref)
        passed = n_diff == 0 if exact else same >= 99.9
        print(f"{'PASS' if passed else 'FAIL'} {label}: identical {same:.4f}%"
              f"  values ref {vals[:10]} ours {np.unique(got)[:10]}")
    else:
        rn, gn = np.isnan(ref), np.isnan(got)
        both = ~rn & ~gn
        d = np.abs(ref[both].astype(np.float64) - got[both])
        scale = np.abs(ref[both]).mean() if both.any() else 0.0
        same_nan = np.mean(rn == gn) * 100
        if d.size == 0:
            passed = bool(rn.all() and gn.all()) and n_diff == 0
            print(f"{'PASS' if passed else 'FAIL'} {label}: no pixels valid in both"
                  f" (NaN pattern equal {same_nan:.4f}%)")
        else:
            median, q99 = np.median(d), np.percentile(d, 99)
            passed = n_diff == 0 if exact else same_nan >= 99.9 and median <= 0.05 * scale
            passed = passed and (p99 is None or q99 <= p99)
            limit = f" (limit {p99:.4g})" if p99 is not None else ""
            print(f"{'PASS' if passed else 'FAIL'} {label}: NaN pattern equal {same_nan:.4f}% | |diff| median"
                  f" {median:.4g} p99 {q99:.4g}{limit} max {d.max():.4g} | mean |ref| {scale:.4g}")
    if n_diff:
        print(f"   {n_diff} of {ref.size} values differ bitwise")
    return passed


def main() -> int:
    args = sys.argv[1:]
    exact = "--exact" in args
    p99 = None
    if "--p99" in args:
        i = args.index("--p99")
        p99 = float(args[i + 1])
        del args[i:i + 2]
    ref_path, got_path = [a for a in args if a != "--exact"]
    ref, got = np.load(ref_path), np.load(got_path)
    if ref.shape != got.shape:
        print(f"FAIL compare: shape mismatch: reference {ref.shape} vs ours {got.shape}")
        return 1
    if ref.ndim == 3:
        passed = True
        for b in range(ref.shape[0]):
            passed = report(ref[b], got[b], f"band {b}", exact, p99) and passed
    else:
        passed = report(ref, got, "all", exact, p99)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
