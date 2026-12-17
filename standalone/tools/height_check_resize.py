"""Check height resampling formulas against skimage and scipy."""
import numpy as np
from skimage.transform import resize


def mirror(idx, n):
    s2 = 2 * n - 2
    idx = np.where(idx < 0, -idx, idx)
    idx = idx % s2
    return np.where(idx >= n, s2 - idx, idx)


def axis_linear(n_in, n_out):
    zoom = np.float64(n_in) / np.float64(n_out)
    cc = (np.arange(n_out, dtype=np.float64) + 0.5) * zoom - 0.5
    # scipy map_coordinate, mirror mode (cc may be slightly outside [0, n_in - 1])
    s2 = 2 * n_in - 2
    neg = cc < 0
    cc = np.where(neg, -cc, cc)
    hi = cc > n_in - 1
    c2 = cc - s2 * np.floor(cc / s2)
    c2 = np.where(c2 >= n_in, s2 - c2, c2)
    cc = np.where(hi, c2, cc)
    start = np.floor(cc)
    x = cc - start
    w0 = 1.0 - x
    w1 = 1.0 - w0
    start = start.astype(np.int64)
    return mirror(start, n_in), mirror(start + 1, n_in), w0, w1


def axis_nearest(n_in, n_out):
    zoom = np.float64(n_in) / np.float64(n_out)
    cc = (np.arange(n_out, dtype=np.float64) + 0.5) * zoom - 0.5
    cc = np.where(cc < 0, -cc, cc)
    start = np.floor(cc + 0.5).astype(np.int64)
    return mirror(start, n_in)


def emulate_linear(a, n_out, rows, cols):
    r0, r1, wy0, wy1 = axis_linear(a.shape[0], n_out)
    c0, c1, wx0, wx1 = axis_linear(a.shape[1], n_out)
    R, C = np.meshgrid(rows, cols, indexing="ij")
    v = lambda r, c: a[r[R], c[C]].astype(np.float64)
    t = (v(r0, c0) * wy0[R]) * wx0[C]
    t = t + (v(r0, c1) * wy0[R]) * wx1[C]
    t = t + (v(r1, c0) * wy1[R]) * wx0[C]
    t = t + (v(r1, c1) * wy1[R]) * wx1[C]
    return t.astype(np.float32)


def check_linear(n_in, n_out, rng):
    a = (rng.integers(1, 12000, size=(n_in, n_in)).astype(np.float32) - 1000.0) / 10000.0
    ref = resize(a, (n_out, n_out), preserve_range=True, order=1).astype(np.float32)
    sel = np.unique(np.concatenate([np.arange(40), np.arange(n_out - 40, n_out), rng.integers(0, n_out, 400)]))
    got = emulate_linear(a, n_out, sel, sel)
    want = ref[np.ix_(sel, sel)]
    print(f"linear {n_in}->{n_out}: bit-identical {np.mean(got.view(np.int32) == want.view(np.int32))*100:.4f}%"
          f" max|d| {np.abs(got - want).max():.3g}")


def check_nearest(n_in, n_out, rng):
    a = np.tile(np.arange(n_in, dtype=np.float32), (2, 1))
    ref = resize(a.T, (n_out, 2), preserve_range=True, order=0)[:, 0].astype(np.int64)
    got = axis_nearest(n_in, n_out)
    print(f"nearest {n_in}->{n_out}: rows identical {np.mean(got == ref)*100:.4f}%")
    m = (rng.random((n_in, n_in)) > 0.5).astype(np.uint8)
    ref2 = resize(m.astype(np.float32), (n_out, n_out), preserve_range=True, order=0).astype(np.uint8)
    got2 = m[np.ix_(got, got)]
    print(f"nearest 2-D mask: identical {np.mean(got2 == ref2)*100:.4f}%")


def gauss_weights(sigma, radius):
    x = np.arange(-radius, radius + 1)
    phi = np.exp(-0.5 / (sigma * sigma) * x ** 2)
    return phi / phi.sum()


def check_down(n_in, n_out, rng):
    a = rng.random((n_in, n_in)).astype(np.float32) * 12000
    blobs = resize(rng.random((n_in // 200, n_in // 200)), (n_in, n_in), order=0) > 0.6
    a[blobs] = np.nan
    a[rng.random((n_in, n_in)) > 0.97] = np.nan
    # Python path (base.py GeoRasterData.resample)
    data = a[np.newaxis]
    nan_mask = np.isnan(data)
    filled = np.where(nan_mask, 0.0, data)
    ref = resize(filled, (1, n_out, n_out), order=1, preserve_range=True, anti_aliasing=False)
    nm = resize(nan_mask.astype(np.float32), (1, n_out, n_out), order=0, preserve_range=True) > 0.5
    ref[nm] = np.nan
    ref = ref[0]
    # emulation: f = n_in / n_out (6), samples at f*o + (f-1)/2 for linear, nearest at f*o + f/2
    f = n_in // n_out
    o = np.arange(n_out)
    lo = f * o + (f - 2) // 2
    fl = np.where(np.isnan(a), np.float32(0), a).astype(np.float64)
    t = (fl[np.ix_(lo, lo)] * 0.5) * 0.5
    t = t + (fl[np.ix_(lo, lo + 1)] * 0.5) * 0.5
    t = t + (fl[np.ix_(lo + 1, lo)] * 0.5) * 0.5
    t = t + (fl[np.ix_(lo + 1, lo + 1)] * 0.5) * 0.5
    got = t.astype(np.float32)
    sigma = (f - 1) / 2
    radius = int(4.0 * sigma + 0.5)
    w = gauss_weights(sigma, radius)
    m = np.isnan(a).astype(np.float32)
    nn = f * o + f // 2
    # pass 1 along rows (axis 0) at sampled rows, all columns, stored as float32
    rows = mirror(nn[:, None] + np.arange(-radius, radius + 1)[None, :], n_in)
    acc = m[nn].astype(np.float64) * w[radius]
    for k in range(radius, 0, -1):
        acc = acc + (m[rows[:, radius - k]].astype(np.float64) + m[rows[:, radius + k]].astype(np.float64)) * w[radius - k]
    tmp = acc.astype(np.float32)
    cols = mirror(nn[:, None] + np.arange(-radius, radius + 1)[None, :], n_in)
    acc = tmp[:, nn].astype(np.float64) * w[radius]
    for k in range(radius, 0, -1):
        acc = acc + (tmp[:, cols[:, radius - k]].astype(np.float64) + tmp[:, cols[:, radius + k]].astype(np.float64)) * w[radius - k]
    sm = acc.astype(np.float32)
    got[sm > 0.5] = np.nan
    rn, gn = np.isnan(ref), np.isnan(got)
    both = ~rn & ~gn
    print(f"down {n_in}->{n_out}: NaN equal {np.mean(rn == gn)*100:.4f}% ({np.sum(rn != gn)} px differ),"
          f" bit-identical finite {np.mean(ref[both].view(np.int32) == got[both].view(np.int32))*100:.4f}%")
    print("gaussian weights", repr(w))


def main():
    rng = np.random.default_rng(0)
    check_linear(5490, 10980, rng)
    check_linear(1830, 10980, rng)
    check_nearest(7320, 10980, rng)
    check_down(10980, 1830, rng)


if __name__ == "__main__":
    main()
