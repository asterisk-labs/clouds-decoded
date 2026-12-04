import logging
import numpy as np
import rasterio as rio
from scipy.interpolate import RegularGridInterpolator
from multiprocessing import Queue, Process
import rtree

from clouds_decoded.data import Sentinel2Scene
from clouds_decoded.constants import BAND_RESOLUTIONS
from .physics import RotationTransform
from .shared_arrays import SharedArray

logger = logging.getLogger(__name__)


def _interp_dtype(values):
    """The dtype RegularGridInterpolator keeps ``values`` in: float64 unless already float."""
    return None if np.issubdtype(np.asarray(values).dtype, np.inexact) else np.float64


class Column:
    def __init__(self,bands,points,footprint_id,mask=None):
        self.bands = bands
        self.points = points
        self.footprint_id = footprint_id
        self.direction = 'up' if footprint_id % 2 == 0 else 'down'
        self.mask = mask

    
class RetrievalCube:
    """
    Object to store height retrievals for a scene. The cube is a 3D array of X-Y-Z where Z is the number of height steps
    """

    def __init__(self,retrievals,coords,conf):
        self.conf = conf
        self.retrievals = retrievals
        self.coords = coords
        self.ids = np.arange(len(retrievals))
        self.clean_nans()

    def clean_nans(self):
        """
        Remove any retrievals that are NaN
        """
        mask = ~np.any(np.isnan(self.retrievals),axis=1)
        self.retrievals = self.retrievals[mask]
        self.coords = self.coords[mask]
        self.ids = self.ids[mask]
        
    def createRtree(self):
        """
        Create an R-tree (in X and Y) for the retrieval cube
        """
        def generate_points():
            for id in range(len(self.ids)):
                coord = self.coords[id]
                retrieval = self.retrievals[id]
                yield id, (coord[0], coord[1], coord[0], coord[1]), retrieval
        
        self.idx = rtree.index.Index(generate_points())

    def getNearestRetrievals(self,point,N=1):
        """
        Get the nearest retrieval to a point
        """
        ids = list(self.idx.nearest(point,N))
        return self.coords[ids], self.retrievals[ids]

    
    def queryRadius(self,point,radius):
        """
        Query the R-tree for all retrievals within a radius of a point
        """
        x_min = point[0] - radius
        x_max = point[0] + radius
        y_min = point[1] - radius
        y_max = point[1] + radius
        ids = list(self.idx.intersection((x_min, y_min, x_max, y_max)))
        return self.coords[ids], self.retrievals[ids]

class ColumnExtractor:
    def __init__(self, scene: Sentinel2Scene, conf, mask=None):
        # Honour conf.bands when it is set. Historically this was ignored --
        # every band the scene happened to hold was correlated, whatever the
        # config said -- so a `bands:` list in the yaml silently did nothing.
        # The reference band is always kept; it is the anchor all offsets are
        # measured from.
        wanted = list(getattr(conf, "bands", None) or [])
        if wanted:
            keep = [b for b in wanted if b in scene.bands]
            if conf.reference_band in scene.bands and conf.reference_band not in keep:
                keep.insert(0, conf.reference_band)
            missing = [b for b in wanted if b not in scene.bands]
            if missing:
                logger.warning("Requested bands not present in scene, ignoring: %s", missing)
            if len(keep) < 2:
                raise ValueError(
                    f"cloud_height needs >=2 bands present in the scene; "
                    f"config asked for {wanted}, scene has {sorted(scene.bands)}"
                )
            bands = {b: scene.bands[b] for b in keep}
        else:
            bands = scene.bands
        self.angle = scene.image_azimuth
        self.conf = conf

        # Every worker reads the whole scene, so it lives in shared memory and
        # each worker attaches to it rather than getting a copy, whatever the
        # start method (see shared_arrays.py). The bands and mask are stored as
        # the float64 arrays RegularGridInterpolator would otherwise make from
        # the integer rasters (scipy converts any non-float array), so the
        # interpolators wrap the shared block directly and give the same values.
        # The footprints are only indexed (getFootprintID), so they keep their
        # dtype.
        self._shared = {}
        try:
            self.bands = {b: self._share(f"band:{b}", data, _interp_dtype(data))
                          for b, data in bands.items()}
            self.footprints = {b: self._share(f"footprint:{b}", fp)
                               for b, fp in scene.footprints.items()}
            self.mask = None if mask is None else self._share("mask", mask, _interp_dtype(mask))
            self._build_interpolators()
        except BaseException:
            self.release()      # e.g. shared memory full: free what was made so far
            raise

        self.original_resolution = BAND_RESOLUTIONS[conf.reference_band]
        self.along_track_resolution = conf.along_track_resolution
        self.across_track_resolution = conf.across_track_resolution
        self.width = conf.convolved_size_across_track
        self.stride = conf.stride
        self.reference_band = conf.reference_band
        self.unrotated_origin_column, self.col_shape = self.getUnrotatedOriginColumn()
        self.rotation = RotationTransform(self.angle)

    def _share(self, key, values, dtype=None):
        """Copy ``values`` into a shared block and return the block's array."""
        self._shared[key] = SharedArray.copy_of(values, dtype)
        return self._shared[key].array

    def _build_interpolators(self):
        """(Re)build the readers on the shared arrays. Cheap: nothing is copied."""
        self.band_interpolators = self.getBandInterpolators(self.bands)
        if self.mask is not None:
            self.mask_interpolator = self.getMaskInterpolator(self.mask)
        else:
            self.mask_interpolator = None

    def __getstate__(self):
        # Sent to each worker when it is started by spawn or forkserver (a
        # forked worker inherits the object and never pickles it). The shared
        # blocks pickle as their names; the arrays and interpolators that view
        # them are left out and rebuilt on the other side.
        state = self.__dict__.copy()
        for k in ("bands", "footprints", "mask", "band_interpolators", "mask_interpolator"):
            state.pop(k, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        arrays = {k: s.array for k, s in self._shared.items()}
        self.bands = {k.split(":", 1)[1]: a for k, a in arrays.items() if k.startswith("band:")}
        self.footprints = {k.split(":", 1)[1]: a for k, a in arrays.items() if k.startswith("footprint:")}
        self.mask = arrays.get("mask")
        self._build_interpolators()

    def release(self):
        """Let go of the shared scene data; the extractor is unusable afterwards.

        The process that built the extractor frees the memory; a worker only
        drops its own handle. The views are dropped first, or the blocks could
        not be closed.
        """
        self.bands = self.footprints = self.mask = None
        self.band_interpolators = self.mask_interpolator = None
        for s in self._shared.values():
            s.release()
        self._shared = {}

    def getBandInterpolators(self,bands):
        """
        Get interpolators for the bands

        Sample k of a band sits at the CENTRE of its pixel, (k + 0.5) * res
        from the tile origin, not at k * res. Every band shares that origin, so
        indexing them all as k * res mis-places each one by half of its OWN
        pixel and leaves a fixed inter-band shift of 0.5 * (res_band - res_ref):

            10 m bands  0 m      20 m bands  +5 m      60 m bands  +25 m

        For a 3 m along-track grid that is 8.3 cells on the 60 m bands. It is
        invisible to any all-10 m configuration -- which is every two-band
        diagnostic, B02/B03/B04 -- because the term cancels exactly. It only
        appears once bands of different resolutions are correlated together,
        i.e. in the shipped 13-band retrieval.

        There it becomes a DETECTOR PARITY artefact, because the shift is fixed
        while the parallax offsets flip sign with parity: band k's features sit
        at o_k(h)*s - eps_k while the search runs over o_k(h)*s, so one parity
        is pulled by -eps and the other by +eps.

        The correction is written relative to the reference band rather than as
        the absolute (k + 0.5) * res, so the reference band's coordinates are
        unchanged.
        Unaffected by offset_rounding, which is a separate (and now fixed) truncation bug.
        """
        assert isinstance(bands, dict), "Bands must be a dictionary"
        ref_res = BAND_RESOLUTIONS[self.conf.reference_band]
        interpolators = {}
        for band in bands.keys():
            res = BAND_RESOLUTIONS[band]
            half = 0.5 * (res - ref_res)
            interpolators[band] = RegularGridInterpolator((
                    np.arange(bands[band].shape[0]) * res + half,
                    np.arange(bands[band].shape[1]) * res + half
                ),
                bands[band],
                fill_value=np.nan,
                bounds_error=False,
                method='linear'
            )
        return interpolators
    
    def getMaskInterpolator(self, mask):
        """
        Get interpolator for the binary cloud mask.
        Infers the mask resolution from the scene extent and mask shape,
        so it works correctly regardless of the mask's native resolution.
        """
        # Compute scene extent from the reference band
        ref_band = getattr(self, 'reference_band', self.conf.reference_band)
        ref_res = getattr(self, 'original_resolution', BAND_RESOLUTIONS[ref_band])
        ref_shape = self.bands[ref_band].shape
        scene_extent_y = ref_shape[0] * ref_res
        scene_extent_x = ref_shape[1] * ref_res

        # Derive mask pixel size from the scene extent and mask dimensions
        mask_res_y = scene_extent_y / mask.shape[0]
        mask_res_x = scene_extent_x / mask.shape[1]

        return RegularGridInterpolator((
                np.arange(mask.shape[0]) * mask_res_y,
                np.arange(mask.shape[1]) * mask_res_x
            ),
            mask,
            fill_value=0, # Assume clear if out of bounds
            bounds_error=False,
            method='nearest' # Binary mask, so nearest neighbor
        )

    def getUnrotatedOriginColumn(self):
        """
        Get the unrotated column of points 
        """
        # Find length of column in metres, based on height of image, angle, and along track resolution
        col_length = self.bands[self.reference_band].shape[0] * self.original_resolution / np.abs(np.cos(self.angle))

        # Get the width of the column in metres
        row_length = self.width
        assert row_length % self.across_track_resolution == 0, "CONVOLVED_SIZE_ACROSS_TRACK must be a multiple of ACROSS_TRACK_RESOLUTION"

        # Add a buffer to the length, equal to the 2x width of the column (to allow for rotation)
        col_length += 2 * row_length

        # Get coordinates of unrotated column (in metres)
        xs = np.arange(0, row_length, self.across_track_resolution)
        ys = np.arange(-row_length, col_length - row_length, self.along_track_resolution)
        points = np.meshgrid(xs, ys)
        points = np.array([points[0].flatten(), points[1].flatten()])
        return points, (len(ys), len(xs))
    
    def extractRotatedColumn(self, col_start):
        """
        Extract a column of pixels from the bands, rotate it by the given angle, and return the rotated bands
        """
        points = self.rotation(self.unrotated_origin_column) # Rotate the points
        points += np.array([[col_start],[0]]) # Final, translated points

        footprint_id = self.getFootprintID(points)
        if footprint_id is None:
            return None
        
        rotated_bands = {}
        for band in self.bands.keys():
            rotated_band = self.band_interpolators[band]((points[1].flatten(),points[0].flatten()))
            rotated_band = rotated_band.reshape(self.col_shape)
            rotated_bands[band] = rotated_band

        rotated_mask = None
        if self.mask_interpolator is not None:
             rotated_mask = self.mask_interpolator((points[1].flatten(), points[0].flatten()))
             rotated_mask = rotated_mask.reshape(self.col_shape)
             # Binarize again just in case interpolation did something weird
             rotated_mask = (rotated_mask > 0.5).astype(bool)

        points = self.reshapePointsToArr(points,self.col_shape)
        return Column(rotated_bands,points,footprint_id, mask=rotated_mask)
    
    def reshapePointsToArr(self,points,shape):
        points = np.reshape(points,(2,shape[0],shape[1]))
        points = np.moveaxis(points,0,-1)
        return points
    
    def getFootprintID(self, points):
        """The detector ID shared by every point of the column, or None.

        None when the column lies wholly outside the footprint rasters, when it
        touches more than one ID in any band, or when the bands disagree.
        Points outside a raster are ignored, as before.

        Looks each point up by index arithmetic (``_nearest_index``) and tests
        min == max, instead of a 'nearest' RegularGridInterpolator plus
        np.unique. Same answer, ~5x faster; this was the costliest part of
        building a column, and the interpolators held float64 copies of every
        footprint raster (~5 GB for a 13-band tile).
        """
        ys, xs = points[1].ravel(), points[0].ravel()
        fid = None
        for band, footprint in self.footprints.items():
            res = BAND_RESOLUTIONS[band]
            iy = self._nearest_index(ys, footprint.shape[0], res)
            ix = self._nearest_index(xs, footprint.shape[1], res)
            inside = (iy >= 0) & (ix >= 0)
            if not inside.any():
                return None
            ids = footprint[iy[inside], ix[inside]]
            lo = ids.min()
            if lo != ids.max():
                return None
            if fid is None:
                fid = float(lo)
            elif fid != lo:
                return None
        return fid

    @staticmethod
    def _nearest_index(coord, n, res):
        """Index of the nearest of n samples at 0, res, 2*res, ...; -1 outside.

        Matches RegularGridInterpolator(method='nearest', bounds_error=False):
        outside means beyond the first or last sample (not half a pixel past
        it), and a point exactly half-way goes to the lower index.
        """
        f = coord / res
        i = np.clip(np.floor(f), 0, max(n - 2, 0)).astype(np.int64)
        idx = i + ((f - i) > 0.5)
        idx[(coord < 0) | (coord > (n - 1) * res)] = -1
        return idx


    def __getitem__(self,idx):
        col_start = int(idx * self.stride)
        column = self.extractRotatedColumn(col_start)
        if column is None:
            return None
        if column.bands is None:
            return None
        return column
        
    def __len__(self):
        base_length = self.bands[self.reference_band].shape[1] * self.original_resolution * (1 + np.abs(np.sin(self.angle)))
        return int(base_length / self.stride)
    
    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

class ColumnIterator:
    def __init__(self, extractor, n_workers, max_queue_size=None):
        if max_queue_size is None:
            max_queue_size = n_workers * 2
        self.length = len(extractor)
        self.queue = Queue(maxsize=max_queue_size)
        # A static target, so that starting the producer under spawn pickles
        # only these arguments, not this object (which holds the Process).
        self.process = Process(target=ColumnIterator._worker,
                               args=(self.queue, self.length, n_workers))
        self.process.start()

    @staticmethod
    def _worker(queue, length, n_workers):
        """Produce one queue item per column: its index.

        The consumers build the columns themselves (see
        ``CloudHeightProcessor._worker_job``). Building them here, in this one
        process, capped the whole retrieval at ~1 column/s and pickled ~90 MB
        per column through a temp dir.

        Every exit path must send the sentinels, or the consumers block for
        ever: they only stop on None, and the main loop only stops once it has
        counted one result per column.
        """
        try:
            for i in range(length):
                queue.put(i)        # blocks while the queue is full
        finally:
            for _ in range(n_workers):
                queue.put(None)

    def __iter__(self):
        return self

    def __next__(self):
        column = self.queue.get()
        if column is None:
            self.process.join() 
            raise StopIteration
        return column

    def close(self):
        """Terminate the producer process if still running."""
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=5)

    def __len__(self):
        return self.length
