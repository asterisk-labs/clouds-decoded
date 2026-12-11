"""The vectorised cloud-height steps must reproduce the loops they replaced.

Each test runs the fast version and a straightforward reference on random toy
data and asks for the same answer:

* ``_correlateAtHeights`` (all heights at once) against ``_correlateAtHeight``
  called once per height;
* ``_nearest_index`` (the footprint and mask lookup) against scipy's
  ``RegularGridInterpolator(method='nearest')``, which it replaced;
* ``_smooth_scores`` (one sparse weight matrix) against the original
  one-grid-point-at-a-time loop.
"""
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from clouds_decoded.modules.cloud_height.config import CloudHeightConfig
from clouds_decoded.modules.cloud_height.data import ColumnExtractor
from clouds_decoded.modules.cloud_height.processor import CloudHeightProcessor

BANDS = ["B02", "B03", "B04", "B05", "B8A", "B11"]


def _column_bands(rows, across, seed, constant_band=None):
    rng = np.random.default_rng(seed)
    bands = {b: rng.normal(size=(rows, across)) for b in BANDS}
    if constant_band is not None:
        bands[constant_band][:] = 3.0      # std == 0: normalised by mean only
    return bands


@pytest.mark.parametrize("rounding", ["nearest", "truncate"])
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("constant_band", [None, "B05"])
def test_correlate_all_heights_matches_one_at_a_time(rounding, direction, constant_band):
    proc = CloudHeightProcessor(CloudHeightConfig(bands=BANDS, offset_rounding=rounding))
    along = proc.config.convolved_size_along_track // proc.config.along_track_resolution
    across = proc.gaussian_kernel.shape[1]
    bands = _column_bands(400, across, seed=1, constant_band=constant_band)

    # 200: every height fits; 40 and 360: near the ends, so some heights push a
    # patch out of the column and must score 0.
    for centre in (200, 40, 360):
        new = proc._correlateAtHeights(bands, centre, direction)
        old = np.array([proc._correlateAtHeight(bands, centre, along, h, direction)
                        for h in proc.config.heights])
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-12)
        # tie_break relies on tied heights being EXACTLY tied, in both versions.
        np.testing.assert_array_equal(np.diff(new) == 0, np.diff(old) == 0)


@pytest.mark.parametrize("res", [10.0, 20.0, 60.0, 18.3])
def test_nearest_index_matches_nearest_interpolator(res):
    n = 50
    rgi = RegularGridInterpolator((np.arange(n) * res,), np.arange(n, dtype=float),
                                  method="nearest", bounds_error=False, fill_value=-1)
    rng = np.random.default_rng(2)
    k = np.arange(n - 1)
    coords = np.concatenate([
        rng.uniform(-2 * res, (n + 1) * res, 5000),     # random, inside and outside
        k * res,                                        # exactly on a sample
        (k + 0.5) * res,                                # exactly half-way: goes down
        [0.0, (n - 1) * res,                            # first and last sample
         -1e-9, (n - 1) * res + 1e-9],                  # just outside either end
    ])
    expected = rgi(coords[:, None]).astype(np.int64)
    np.testing.assert_array_equal(ColumnExtractor._nearest_index(coords, n, res), expected)


def _smooth_scores_reference(scores, coords, grid_points, valid, sigma):
    """The original loop from _smooth_and_grid, with a brute-force box query in
    place of the R-tree (same box: |dx| <= 2 sigma and |dy| <= 2 sigma)."""
    out = np.full((len(grid_points), scores.shape[1]), np.nan)
    for i, point in enumerate(grid_points):
        if not valid[i]:
            continue
        near = np.all(np.abs(coords - point) <= 2 * sigma, axis=1)
        if not near.any():
            continue
        found, s = coords[near], scores[near]
        dists = np.linalg.norm(found - point, axis=1)
        if np.min(dists) < sigma * 1.5:
            weights = np.exp(-0.5 * (dists / sigma) ** 2) * np.max(s, axis=1) ** 2
            if np.sum(weights) > 0:
                weights /= np.sum(weights)
                out[i] = np.sum(s * weights[:, None], axis=0)
    return out


def test_smooth_scores_matches_per_point_loop():
    rng = np.random.default_rng(3)
    sigma = 180.0
    # Retrievals scattered over the left part of a 3 km square, so the right
    # part has grid points with no neighbour at all.
    coords = rng.uniform([0, 0], [2000, 3000], size=(300, 2))
    scores = rng.normal(size=(300, 40))
    # A corner where every curve is all zeros (what a constant patch gives):
    # weights are scaled by peak**2, so near grid point (0, 0) they sum to 0.
    flat = (coords[:, 0] < 400) & (coords[:, 1] < 400)
    scores[flat] = 0.0

    gx, gy = np.meshgrid(np.arange(0, 3000, sigma), np.arange(0, 3000, sigma))
    grid_points = np.column_stack([gx.ravel(), gy.ravel()])
    valid = rng.random(len(grid_points)) > 0.2          # some cells clear
    valid[0] = True                                     # grid point (0, 0)

    new = CloudHeightProcessor._smooth_scores(scores, coords, grid_points, valid, sigma)
    old = _smooth_scores_reference(scores, coords, grid_points, valid, sigma)
    np.testing.assert_array_equal(np.isnan(new), np.isnan(old))
    np.testing.assert_allclose(new, old, rtol=0, atol=1e-12, equal_nan=True)
    # Every NaN rule must actually be exercised, or the comparison proves little.
    assert np.isnan(new[~valid]).all() and np.isfinite(new).any()
    assert np.isnan(new[valid & (grid_points[:, 0] > 2600)]).all()   # no neighbour
    assert flat.any() and np.isnan(new[0]).all()                     # weights sum to 0

    # The order the workers finish in must not change a single bit.
    perm = rng.permutation(len(scores))
    shuffled = CloudHeightProcessor._smooth_scores(scores[perm], coords[perm],
                                                   grid_points, valid, sigma)
    np.testing.assert_array_equal(shuffled, new)
