"""Cloud height must not depend on how worker processes are started.

Linux forks its workers (before Python 3.14); Windows and macOS spawn them, and
Linux uses forkserver from Python 3.14. The scene data reaches the workers
through shared memory in every case, so the result must be the same, and no
shared block may outlive the run.
"""
import glob
import multiprocessing
import os
import pickle
import sys

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import Affine

from clouds_decoded.constants import BAND_RESOLUTIONS
from clouds_decoded.modules.cloud_height.config import CloudHeightConfig
from clouds_decoded.modules.cloud_height.processor import CloudHeightProcessor
from clouds_decoded.modules.cloud_height.shared_arrays import SharedArray

START_METHODS = [m for m in ("fork", "forkserver", "spawn")
                 if m in multiprocessing.get_all_start_methods()]


def _sum_in_child(shared, out):
    out.put(float(shared.array.sum()))
    shared.release()


def _leaked_blocks():
    """Our shared blocks still present in /dev/shm (POSIX only)."""
    return glob.glob(f"/dev/shm/cth_{os.getpid()}_*")


class _Scene:
    """The parts of Sentinel2Scene that the cloud-height processor reads."""

    def __init__(self, n=300, seed=0):
        rng = np.random.default_rng(seed)
        base = rng.integers(1000, 5000, size=(n + 20, n), dtype=np.uint16)
        # Shift each band along track, so the correlation peaks off zero height.
        self.bands = {"B02": base[0:n], "B03": base[3:n + 3], "B04": base[6:n + 6]}
        self.footprints = {b: np.ones((n, n), np.uint8) for b in self.bands}
        self.image_azimuth = 0.2
        self.transform = Affine(10, 0, 500000, 0, -10, 6000000)
        self.crs = CRS.from_epsg(32637)
        self.scene_directory = "synthetic"

    def get_scene_size_meters(self):
        h, w = self.bands["B02"].shape
        return float(w * BAND_RESOLUTIONS["B02"]), float(h * BAND_RESOLUTIONS["B02"])


def _run(start_method):
    ctx_before = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method(start_method, force=True)
    try:
        cfg = CloudHeightConfig(bands=["B02", "B03", "B04"], max_height=3000,
                                height_step=250, n_workers=2, stall_timeout=120)
        mask = np.ones((300, 300), np.uint8)
        return CloudHeightProcessor(cfg)._process(_Scene(), cloud_mask=mask).data
    finally:
        multiprocessing.set_start_method(ctx_before, force=True)


@pytest.mark.parametrize("start_method", START_METHODS)
def test_shared_array_reaches_a_child_without_copy(start_method):
    ctx = multiprocessing.get_context(start_method)
    values = np.arange(1000, dtype=np.uint16).reshape(10, 100)
    shared = SharedArray.copy_of(values, np.float64)
    assert len(pickle.dumps(shared)) < 300          # the address, not the data
    out = ctx.Queue()
    p = ctx.Process(target=_sum_in_child, args=(shared, out))
    p.start()
    assert out.get(timeout=60) == float(values.sum())
    p.join(timeout=60)
    assert p.exitcode == 0
    shared.release()
    shared.release()                                 # a second call is harmless
    assert not _leaked_blocks()


def test_same_heights_whatever_the_start_method():
    results = {m: _run(m) for m in START_METHODS}
    ref = results[START_METHODS[0]]
    assert np.isfinite(ref).any(), "synthetic scene produced no heights at all"
    for m, r in results.items():
        assert np.array_equal(r, ref, equal_nan=True), f"{m} differs from {START_METHODS[0]}"
    assert not _leaked_blocks()


@pytest.mark.skipif(sys.platform == "win32", reason="checks /dev/shm")
def test_no_block_left_after_a_failed_run(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("worker start failed")
    monkeypatch.setattr(multiprocessing.Process, "start", boom)
    cfg = CloudHeightConfig(bands=["B02", "B03", "B04"], n_workers=2)
    with pytest.raises(RuntimeError, match="worker start failed"):
        CloudHeightProcessor(cfg)._process(_Scene(), cloud_mask=np.ones((300, 300), np.uint8))
    assert not _leaked_blocks()


def test_extractor_pickles_without_the_scene():
    """What spawn sends each worker: block names, not band rasters."""
    from clouds_decoded.modules.cloud_height.data import ColumnExtractor
    scene = _Scene()
    cfg = CloudHeightConfig(bands=["B02", "B03", "B04"])
    ex = ColumnExtractor(scene, cfg, mask=np.ones((300, 300), np.uint8))
    try:
        # Only the template column (a small grid of points) travels as data;
        # bands, mask and footprints travel as block names.
        sent = pickle.dumps(ex)
        assert len(sent) < ex.unrotated_origin_column.nbytes + 20_000
        clone = pickle.loads(sent)                   # what a worker rebuilds
        try:
            a, b = ex[3], clone[3]
            for band in a.bands:
                assert np.array_equal(a.bands[band], b.bands[band], equal_nan=True)
            assert np.array_equal(a.mask, b.mask) and a.footprint_id == b.footprint_id
        finally:
            clone.release()
    finally:
        ex.release()
    assert not _leaked_blocks()
