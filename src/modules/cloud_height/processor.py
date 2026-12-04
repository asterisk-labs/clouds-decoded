import itertools
import numpy as np
from tqdm import tqdm
import multiprocessing
import queue
import logging
from rasterio.transform import Affine
from scipy import sparse
from scipy.spatial import cKDTree


# Standardized Imports
from typing import Optional, Union
from pathlib import Path
from clouds_decoded.data import Sentinel2Scene, CloudHeightGridData, CloudHeightMetadata, CloudMaskData
from clouds_decoded.base_processor import BaseProcessor
from .data import ColumnExtractor, ColumnIterator, RetrievalCube
from .physics import heightsToOffsets
from .config import CloudHeightConfig
from clouds_decoded.constants import (BAND_RESOLUTIONS, BAND_TIME_DELAYS,
                                      ORBITAL_VELOCITY, SPACECRAFT_ALTITUDE)

# Module-level logger setup
logger = logging.getLogger(__name__)

class CloudHeightProcessor(BaseProcessor):
    """Stereo parallax-based cloud height retrieval from Sentinel-2 multi-band time delays.

    Exploits the push-broom sensor's inter-band acquisition delays to detect
    along-track pixel shifts caused by elevated targets. Cross-correlation of
    shifted band patches at candidate heights produces a correlation cube that
    is smoothed and gridded into a cloud-top height map.
    """

    def __init__(self, config: CloudHeightConfig):
        self.config = config
        self.gaussian_kernel = self._constructGaussianKernel()
        self._offset_cache = {}

    def _process(self, scene: Sentinel2Scene, cloud_mask: Optional[Union[CloudMaskData, np.ndarray, str, Path]] = None) -> CloudHeightGridData:
        """
        Main processing method.
        Args:
            scene: The standardized Sentinel2Scene object.
            cloud_mask: Optional cloud mask to restrict processing to cloudy pixels.
                        Can be CloudMaskData object, numpy array, or path to file.
                        If provided, only pixels where mask > 0 are processed.
        Returns:
            CloudHeightGridData: The result containing the height map.
        """
        logger.info(f"Processing scene: {scene.scene_directory}")
        
        # Resolve mask
        mask_array = None
        if cloud_mask is not None:
             logger.info("Using provided cloud mask.")
             if isinstance(cloud_mask, (str, Path)):
                  try:
                       # Attempt to load as CloudMaskData
                       cm_obj = CloudMaskData.from_file(str(cloud_mask))
                       mask_array = cm_obj.data
                  except (FileNotFoundError, OSError, ValueError, TypeError) as e:
                       logger.warning(f"Could not load {cloud_mask} as CloudMaskData ({e}). Ignoring mask.")
             elif isinstance(cloud_mask, CloudMaskData):
                  mask_array = cloud_mask.data
             elif isinstance(cloud_mask, np.ndarray):
                  mask_array = cloud_mask
             
             # Ensure mask is 2D
             if mask_array is not None:
                  if mask_array.ndim == 3:
                       mask_array = mask_array[0]
                  
                  # If we have a mask, ensure it matches scene dimensions? 
                  # ColumnExtractor's interpolator handles this somewhat, but resolution mismatch might be weird.
                  # Assuming 10m based mask for now.

        width_m, height_m = scene.get_scene_size_meters()
        max_points = int((width_m * height_m) / (self.config.stride ** 2) * 2)
        logger.info(f"Initialized buffer for up to {max_points} points for scene size {width_m:.0f}m x {height_m:.0f}m")

        N_heights = len(self.config.heights)
        heights_buffer = np.zeros((max_points, N_heights), dtype=np.float32)

        coords_buffer = np.zeros((max_points, 2), dtype=np.float32)
        count = 0

        # The workers build their own columns from this extractor; the queue
        # carries only column indices. Its scene data is in shared memory, so
        # every worker uses the same copy whether it is forked (inherits the
        # extractor) or spawned (unpickles it as the names of the shared blocks).
        column_extractor = ColumnExtractor(scene, self.config, mask=mask_array)
        column_iterator = None
        result_queue = multiprocessing.Queue()
        workers = []
        try:
            column_iterator = ColumnIterator(column_extractor, n_workers=self.config.n_workers)
            for _ in range(self.config.n_workers):
                p = multiprocessing.Process(
                    target=self._worker_job,
                    args=(column_extractor, column_iterator.queue, result_queue))
                workers.append(p)
                p.start()

            total_columns = len(column_iterator)
            stall_timeout = self.config.stall_timeout
            with tqdm(total=total_columns, desc="Processing Columns") as pbar:
                for done in range(total_columns):
                    try:
                        result = result_queue.get(timeout=stall_timeout)
                    except queue.Empty:
                        # No result for stall_timeout seconds. A process that
                        # died holding the queue's internal lock leaves every
                        # survivor blocked in get() with nothing raised, so
                        # waiting longer cannot recover it - abort the scene
                        # and let the caller move on to the next one.
                        self._report_stall(
                            column_iterator, workers, done, total_columns,
                            stall_timeout)
                        raise RuntimeError(
                            f"Cloud-height retrieval stalled after "
                            f"{done}/{total_columns} columns "
                            f"(no result for {stall_timeout:.0f}s)")
                    if 'error' in result:
                        logger.error(result['error'])
                    else:
                        retrievals = result.get('retrievals')
                        if retrievals and len(retrievals) > 0:
                            num = len(retrievals)
                            if count + num > max_points:
                                logger.warning("Exceeded buffer space")
                            else:
                                heights_buffer[count:count+num] = retrievals
                                coords_buffer[count:count+num] = result.get('coords')
                                count += num

                    pbar.update(1)
        finally:
            if column_iterator is not None:
                column_iterator.close()
            for p in workers:
                p.join(timeout=10)
            for p in workers:
                if p.is_alive():
                    logger.warning("Terminating unresponsive worker %s", p.pid)
                    p.terminate()
            # Frees the shared scene data. Runs on every exit path (including
            # the stall error) so no block is left behind in shared memory.
            column_extractor.release()

        if count == 0:
             logger.warning("No valid points retrieved. Process aborting.")
             # Return empty result with correct transform
             ref_band = self.config.reference_band
             ref_shape = scene.bands[ref_band].shape
             actual_res = abs(scene.transform.a)
             ref_res = BAND_RESOLUTIONS[ref_band]
             out_stride = self.config.grid_resolution or self.config.stride
             geo_pixel_size = out_stride * actual_res / ref_res
             t = Affine(geo_pixel_size, 0, scene.transform.c, 0, -geo_pixel_size, scene.transform.f)
             return CloudHeightGridData(data=None, transform=t, crs=scene.crs)

        final_heights = heights_buffer[:count]
        final_coords = coords_buffer[:count]

        # Post-Processing
        final_gridded_heights = self._smooth_and_grid(final_heights, final_coords, scene, mask_array)

        # Construct Output Object
        
        # Prepare Metadata
        meta_dict = self.config.model_dump() if hasattr(self.config, 'model_dump') else self.config.dict()
        # Named only when the quality bands are present. A plain height raster
        # is left unnamed so the stats module keeps emitting flat keys -- see
        # CloudHeightMetadata.band_names.
        band_names = []
        if (final_gridded_heights is not None and final_gridded_heights.ndim == 3
                and final_gridded_heights.shape[0] > 1):
            band_names = (["cloud_top_height"]
                          + ["peak_correlation", "fwhm", "tied_span"][:final_gridded_heights.shape[0] - 1])
        meta = CloudHeightMetadata(processing_config=meta_dict, band_names=band_names)

        # Calculate Transform and CRS
        if scene.transform is None:
             raise ValueError("Scene transform is missing. Ensure input scene is georeferenced.")

        # Construct output transform: map grid pixels to actual geographic extent
        # The grid is built in "internal meters" (BAND_RESOLUTIONS-based) but
        # the transform must map to actual geographic coordinates (scene.transform-based).
        ref_band = self.config.reference_band
        actual_res = abs(scene.transform.a)
        ref_res = BAND_RESOLUTIONS[ref_band]
        out_stride = self.config.grid_resolution or self.config.stride
        geo_pixel_size = out_stride * actual_res / ref_res
        transform = Affine(geo_pixel_size, 0, scene.transform.c, 0, -geo_pixel_size, scene.transform.f)
        crs = scene.crs
        
        return CloudHeightGridData(
            data=final_gridded_heights,
            metadata=meta,
            transform=transform,
            crs=crs
        )

    @staticmethod
    def _report_stall(column_iterator, workers, done, total, timeout):
        """Say exactly who is missing, so the next stall names its own cause."""
        dead = [(p.pid, p.exitcode) for p in workers if p.exitcode is not None]
        logger.error(
            "Stalled after %d/%d columns: no result for %.0fs. "
            "producer alive=%s, workers alive=%d/%d.",
            done, total, timeout, column_iterator.process.is_alive(),
            sum(p.is_alive() for p in workers), len(workers))
        for pid, code in dead:
            how = f"signal {-code}" if code < 0 else f"exit code {code}"
            extra = " (SIGKILL - typically the OOM killer)" if code == -9 else ""
            logger.error("  worker %s is gone: %s%s", pid, how, extra)
        if not dead and not column_iterator.process.is_alive():
            logger.error("  the producer exited without sending its sentinels")

    def _worker_job(self, extractor, data_queue, result_queue):
        """Build and process columns until the sentinel arrives.

        Every column index yields exactly one result, or the main loop's count
        never balances. A column that cannot be built counts as empty, as it
        did when a single producer process built them all.
        """
        try:
            self._build_and_process(extractor, data_queue, result_queue)
        finally:
            extractor.release()     # this worker's handle only; the main process frees the data

    def _build_and_process(self, extractor, data_queue, result_queue):
        while True:
            idx = data_queue.get()
            if idx is None:
                break
            try:
                col = extractor[idx]
            except Exception:
                logger.exception("Column %d could not be built; sending it as empty", idx)
                col = None
            if col is None:
                result_queue.put({'retrievals': [], 'coords': []})
                continue
            try:
                retrievals, retrieved_coords = self._processColumn(col)
                result_queue.put({'retrievals': retrievals, 'coords': retrieved_coords})
            except Exception as e:
                result_queue.put({'error': f"column {idx}: {e}"})

    def _processColumn(self, column, brightness_mask=True):
        """
        Processes a single column of pixels to retrieve cloud heights.
        """
        # Unpack configuration for clarity
        along_track_stride = self.config.stride // self.config.along_track_resolution
        along_track_size = self.config.convolved_size_along_track // self.config.along_track_resolution

        # Use the interpolated mask from the column if available
        mask = column.mask if (brightness_mask and column.mask is not None) else None

        target_features = column.bands

        # Determine the range of centers to process based on max parallax offset
        max_offset_val = heightsToOffsets([self.config.max_height] * len(target_features), target_features.keys(), self.config.along_track_resolution)
        max_offset = int(np.ceil(max_offset_val.max()))
        
        shape_0 = column.bands[self.config.reference_band].shape[0]
        if self.config.min_height < 0:
            # Two-sided search: offsets run both ways, so keep the same margin at
            # both ends. Otherwise the negative half of the grid would be clipped
            # by the boundary check near one edge and look artificially unlikely.
            min_offset_val = heightsToOffsets([self.config.min_height] * len(target_features), target_features.keys(), self.config.along_track_resolution)
            margin = max(max_offset, int(np.ceil(np.abs(min_offset_val).max())))
            centres = np.arange(along_track_size // 2 + margin, shape_0 - margin - along_track_size // 2, along_track_stride)
        elif column.direction == 'up':
            centres = np.arange(along_track_size // 2, shape_0 - max_offset - along_track_size // 2, along_track_stride)
        else:
            centres = np.arange(along_track_size // 2 + max_offset, shape_0 - along_track_size // 2, along_track_stride)

        # Extract coordinates of the centers
        centre_x = target_features[self.config.reference_band].shape[1] // 2
        extracted_coords = column.points[centres, centre_x, :]
        
        retrievals = []
        retrieved_coords = []
        for centre, coord in zip(centres, extracted_coords):
            if mask is not None and mask[centre, centre_x] == 0:
                continue
            
            # Call to _correlateAtHeights is now cleaner
            scores = self._correlateAtHeights(target_features, centre, column.direction)
            
            retrievals.append(scores)
            retrieved_coords.append(coord)
            
        return retrievals, retrieved_coords
    
    def _correlateAtHeights(self, footprint_bands, centre, direction):
        """Correlation score at every candidate height for one window centre.

        Same scores as calling ``_correlateAtHeight`` once per height (to
        ~1e-15), but all heights are evaluated together:

        * each band's normalised patch is computed once per distinct start row,
          not once per height -- neighbouring heights mostly share rows;
        * the sum over band pairs uses
              sum_{i<j} <P_i, P_j>_K = (<S, S>_K - sum_i <P_i, P_i>_K) / 2,
          with S = sum_i P_i, so the cost grows with the number of bands, not
          with the number of pairs;
        * heights whose patch starts coincide in every band are scored once
          and share the result, so tied heights stay exactly tied, which
          ``tie_break`` relies on.
        """
        names = list(footprint_bands.keys())
        offsets = self._height_offsets(names, direction)
        along_track_size = self.config.convolved_size_along_track // self.config.along_track_resolution
        scores = np.zeros(len(offsets))

        # _correlateAtHeight skips a band whose offset is NaN.
        use = np.isfinite(offsets).all(axis=0)
        data = [footprint_bands[n] for n, u in zip(names, use) if u]
        n_pairs = len(data) * (len(data) - 1) / 2
        if n_pairs == 0:
            return scores

        # Same arithmetic and rounding as _correlateAtHeight, all heights at once.
        raw_start = (centre - along_track_size / 2) - offsets[:, use]
        if self.config.offset_rounding == "nearest":
            raw_start = np.round(raw_start)          # half-to-even, like round()
        starts = raw_start.astype(np.int64)          # truncates toward zero, like int()

        # A height where any band's patch leaves the column scores 0.
        rows = np.array([d.shape[0] for d in data])
        valid = ((starts >= 0) & (starts + along_track_size <= rows)).all(axis=1)
        if not valid.any():
            return scores

        start_sets, which_set = np.unique(starts[valid], axis=0, return_inverse=True)
        which_set = which_set.reshape(-1)
        kernel = self.gaussian_kernel
        window = np.arange(along_track_size)
        patch_sum = np.zeros((len(start_sets),) + kernel.shape)
        self_terms = np.zeros(len(start_sets))
        for b, band in enumerate(data):
            band_starts, which = np.unique(start_sets[:, b], return_inverse=True)
            which = which.reshape(-1)
            patches = band[band_starts[:, None] + window]      # (n_starts, along, across)
            mean = patches.mean(axis=(1, 2), keepdims=True)
            std = patches.std(axis=(1, 2), keepdims=True)
            patches = patches - mean
            np.divide(patches, std, out=patches, where=std > 0)   # std == 0: mean-subtracted only
            self_terms += np.einsum("nyx,nyx,yx->n", patches, patches, kernel)[which]
            patch_sum += patches[which]

        pair_sum = (np.einsum("nyx,nyx,yx->n", patch_sum, patch_sum, kernel) - self_terms) / 2
        scores[valid] = (pair_sum / kernel.size / n_pairs)[which_set]
        return scores

    def _height_offsets(self, band_names, direction):
        """Patch offsets in along-track cells, shape (n_heights, n_bands).

        Row k is exactly what ``_correlateAtHeight`` computes for height k, so
        the rounded patch starts agree. Cached: it depends only on the band list
        and the detector direction.
        """
        key = (tuple(band_names), direction)
        if key not in self._offset_cache:
            offsets = np.stack([
                heightsToOffsets([h] * len(band_names), band_names,
                                 pixel_size=self.config.along_track_resolution)
                for h in self.config.heights])
            self._offset_cache[key] = -offsets if direction == 'up' else offsets
        return self._offset_cache[key]

    def _correlateAtHeight(self, footprint_bands, centre, along_track_size, height, direction):
        """Score at ONE height. The reference that ``_correlateAtHeights`` must
        reproduce; the pipeline no longer calls it, diagnostics and tests do."""
        pixel_size = self.config.along_track_resolution
        offsets = heightsToOffsets([height] * len(footprint_bands), footprint_bands.keys(), pixel_size=pixel_size)
        if direction == 'up': offsets = -offsets
        
        patches = []
        for i, (name, data) in enumerate(footprint_bands.items()):
            offset = offsets[i]
            if np.isnan(offset): continue
            
            raw_start = centre - along_track_size/2 - offset
            start = int(round(raw_start)) if self.config.offset_rounding == "nearest" else int(raw_start)
            end = start + along_track_size
            if start < 0 or end > data.shape[0]: 
                return 0 # Boundary check
            
            patch = data[start:end, :]
            # Normalize
            # Inline normalization logic check
            if np.std(patch) > 0:
                 patch = (patch - np.mean(patch)) / np.std(patch)
            else:
                 patch = patch - np.mean(patch)
                 
            patches.append(patch)
            
        # Gaussian-weighted cross-correlation
        corr = 0
        n = 0
        for i, patch in enumerate(patches):
            for other_patch in patches[i+1:]:
                corr += np.mean(patch * other_patch * self.gaussian_kernel)
                n += 1
        return corr / n if n > 0 else 0

    def _constructGaussianKernel(self):
        """
        Constructs a Gaussian kernel based on the configuration parameters.
        """
        along_size = self.config.convolved_size_along_track // self.config.along_track_resolution
        across_size = self.config.convolved_size_across_track // self.config.across_track_resolution

        logger.info(f"Constructing Gaussian kernel of size {along_size} x {across_size}")

        x = np.linspace(-across_size // 2, across_size // 2, across_size)
        y = np.linspace(-along_size // 2, along_size // 2, along_size)
        X, Y = np.meshgrid(x, y)

        # Set sigma as half the kernel size
        sigma_x = across_size / 2
        sigma_y = along_size / 2

        kernel = np.exp(-((X**2) / (2 * sigma_x**2) + (Y**2) / (2 * sigma_y**2)))
        kernel /= np.mean(kernel) # Normalize to have mean of 1, so pearson correlation is unaffected
        return kernel

    def _smooth_and_grid(self, heights, coords, scene, mask_array=None):      
        """
        Applies spatial smoothing to the retrieved height correlation scores and grids them.
        """
        logger.info("Smoothing and gridding points...")

        retrievalcube = RetrievalCube(heights, coords, self.config)   # drops NaN retrievals

        grid_stride = self.config.grid_resolution or self.config.stride
        smoothing_sigma = self.config.spatial_smoothing_sigma

        # Use actual scene dimensions
        ref_band = self.config.reference_band
        ref_res = BAND_RESOLUTIONS[ref_band]
        height_m = scene.bands[ref_band].shape[0] * ref_res
        width_m = scene.bands[ref_band].shape[1] * ref_res

        grid_x, grid_y = np.meshgrid(np.arange(0, width_m, grid_stride), np.arange(0, height_m, grid_stride))
        grid_points = np.vstack([grid_x.ravel(), grid_y.ravel()]).T

        # Determine valid grid points based on mask
        valid_mask_indices = np.ones(len(grid_points), dtype=bool)
        if mask_array is not None:
             mask_h, mask_w = mask_array.shape
             res_y = height_m / mask_h
             res_x = width_m / mask_w
             
             idx_x = (grid_points[:, 0] / res_x).astype(int)
             idx_y = (grid_points[:, 1] / res_y).astype(int)
             
             idx_x = np.clip(idx_x, 0, mask_w - 1)
             idx_y = np.clip(idx_y, 0, mask_h - 1)
             
             valid_mask_indices = mask_array[idx_y, idx_x] > 0
        
        smoothed_scores = self._smooth_scores(
            retrievalcube.retrievals, retrievalcube.coords, grid_points,
            valid_mask_indices, smoothing_sigma)

        # Mask where all correlations were NaN (to avoid ValueError in nanargmax)
        all_nan_mask = np.all(np.isnan(smoothed_scores), axis=1)
        
        # Temporarily fill all-NaN rows with 0 so nanargmax doesn't fail
        # We don't care what index is chosen for these rows, as we'll set the height to NaN later
        if np.any(all_nan_mask):
            smoothed_scores[all_nan_mask] = 0.0
        
        # Final Height Selection (argmax of smoothed correlation)
        final_height_indices = np.nanargmax(smoothed_scores, axis=1)
        final_gridded_heights = self.config.heights[final_height_indices]

        if self.config.tie_break == "centre":
            final_gridded_heights = self._tread_centre(
                smoothed_scores, final_height_indices)

        final_gridded_heights = final_gridded_heights.astype(np.float32)
        final_gridded_heights[all_nan_mask] = np.nan

        # Mark zero-height pixels as invalid — height=0 is the search lower
        # bound, not a physically meaningful cloud height. Skipped when the grid
        # is deliberately two-sided: there 0 is an interior point, not a floor,
        # and the negative retrievals are the whole point of the diagnostic.
        if self.config.min_height >= 0:
            final_gridded_heights[final_gridded_heights <= 0] = np.nan

        # Reshape to grid
        if not getattr(self.config, "quality_bands", False):
            return final_gridded_heights.reshape(grid_y.shape)

        # Band 0 stays the height so existing consumers, which all index [0],
        # are unaffected. The quality bands are masked to match it, so a cell is
        # either fully described or fully absent.
        extra = self._quality_bands(smoothed_scores, final_height_indices)
        invalid = ~np.isfinite(final_gridded_heights)
        extra = [np.where(invalid, np.nan, b).astype(np.float32) for b in extra]
        stack = np.stack([final_gridded_heights, *extra])
        return stack.reshape((stack.shape[0],) + grid_y.shape)

    @staticmethod
    def _smooth_scores(scores, coords, grid_points, valid, sigma):
        """Weighted mean score curve at each grid point.

        The neighbours of grid point g are the retrievals inside the square of
        half-width 2*sigma around g, and retrieval i is weighted by
        exp(-d_i^2 / 2 sigma^2) * max(score_i)^2. A point is NaN when it is
        masked out, has no neighbour, has none closer than 1.5*sigma, or its
        weights sum to zero. This is the R-tree box query, one grid point at a
        time, that it replaces, built instead as one sparse
        (grid point x retrieval) weight matrix.

        Args:
            scores: (n_retrievals, n_heights) score curves, NaN-free.
            coords: (n_retrievals, 2) retrieval positions in metres.
            grid_points: (n_points, 2) output grid positions in metres.
            valid: (n_points,) bool, False where the mask says clear.
            sigma: smoothing sigma in metres.

        Returns:
            (n_points, n_heights) smoothed scores, float64.
        """
        out = np.full((len(grid_points), scores.shape[1]), np.nan)
        cells = np.flatnonzero(valid)
        if len(scores) == 0 or len(cells) == 0:
            return out

        # Fixed order, so the sums do not depend on which worker finished first.
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        scores, coords = scores[order], coords[order]

        points = grid_points[cells]
        neighbours = cKDTree(coords).query_ball_point(points, r=2 * sigma, p=np.inf)
        counts = np.fromiter(map(len, neighbours), dtype=np.int64, count=len(neighbours))
        cols = np.fromiter(itertools.chain.from_iterable(neighbours), dtype=np.int64,
                           count=counts.sum())
        rows = np.repeat(np.arange(len(cells)), counts)

        dists = np.linalg.norm(coords[cols] - points[rows], axis=1)
        confs = np.max(scores, axis=1) ** 2
        weights = sparse.csr_matrix(
            (np.exp(-0.5 * (dists / sigma) ** 2) * confs[cols], (rows, cols)),
            shape=(len(cells), len(scores)))
        weight_sum = np.asarray(weights.sum(axis=1)).ravel()
        nearest = np.full(len(cells), np.inf)
        np.minimum.at(nearest, rows, dists)

        ok = (counts > 0) & (nearest < sigma * 1.5) & (weight_sum > 0)
        out[cells[ok]] = (weights[ok] @ scores) / weight_sum[ok, None]
        return out

    def _tread_centre(self, scores, first_max_idx):
        """Midpoint of the tied run of heights that share the winning score.

        The patch offset is rounded to a whole cell of the along-track grid, so
        every candidate height inside one cell-crossing slices the SAME rows out
        of the band array and scores identically. The winning "tread" therefore
        says only that the height lies somewhere inside it, and reporting either
        end is a statement about array ordering rather than about the data --
        ``np.nanargmax`` returns the first maximum and ``config.heights``
        ascends, so the historical answer is the tread's floor, low by half a
        tread. Build the grid descending and the same code returns the ceiling.

        The ties are exact: for two heights on one tread every contributing
        neighbour has an identical score, and the smoothing sums identical
        values with identical weights. ``tol`` is only a guard.

        Args:
            scores: (n_points, n_heights) smoothed correlation scores.
            first_max_idx: ``np.nanargmax(scores, axis=1)``, i.e. the tread floor.

        Returns:
            Height per point, the midpoint of its tied tread.
        """
        heights = np.asarray(self.config.heights)
        last_idx, peak = self._tied_run(scores, first_max_idx)
        centres = 0.5 * (heights[first_max_idx] + heights[last_idx])

        # A tread midpoint only means something if there is a peak to be inside
        # of. Two ways a curve carries no information at all, and both tie far
        # wider than any real tread:
        #   * a constant patch takes the `np.std(patch) > 0` else-branch in
        #     _correlateAtHeight and normalises to all zeros, so every height
        #     scores exactly 0;
        #   * the out-of-range sentinel there also returns 0, so a cell whose
        #     real correlations are all negative peaks at 0 on the clipped tail.
        # Reporting the midpoint of that is inventing a height: the value is
        # (min_height + max_height)/2, so it moves when max_height moves.
        run_span = heights[last_idx] - heights[first_max_idx]
        degenerate = (peak <= 0) | (run_span > self._max_tied_span())
        centres = np.where(degenerate, np.nan, centres)
        return centres.astype(np.float32)

    def _tied_run(self, scores, first_max_idx):
        """End of the exactly-tied run starting at the argmax, and the peak score.

        ``np.nanargmax`` returns the FIRST maximum, so the run starts there;
        walk forward to the first untied column to find where it ends.

        Args:
            scores: (n_points, n_heights) smoothed correlation scores.
            first_max_idx: ``np.nanargmax(scores, axis=1)``.

        Returns:
            ``(last_idx, peak)`` -- the last index of the tied run, and the
            winning score, both per point.
        """
        n, m = scores.shape
        peak = scores[np.arange(n), first_max_idx]
        tol = 1e-9 * np.maximum(np.abs(peak), 1.0)
        # NaN >= x is False, so NaNs terminate a run rather than extend it.
        tied = scores >= (peak - tol)[:, None]
        cols = np.arange(m)[None, :]
        breaks = (~tied) & (cols > first_max_idx[:, None])
        last_idx = np.where(breaks.any(axis=1), breaks.argmax(axis=1) - 1, m - 1)
        return last_idx, peak

    def _quality_bands(self, scores, first_max_idx):
        """Per-cell precision metrics, read off the score curve.

        All three describe how well-localised the winning peak is. None of them
        can tell whether it is in the RIGHT place -- see the ``quality_bands``
        config description.

        Returns:
            ``(peak_correlation, fwhm, tied_span)``. ``fwhm`` and ``tied_span``
            are in metres.
        """
        heights = np.asarray(self.config.heights)
        step = float(self.config.height_step)
        last_idx, peak = self._tied_run(scores, first_max_idx)

        # Half-max is taken against each curve's OWN amplitude, so a strong flat
        # curve and a weak flat curve are described alike; an absolute threshold
        # would conflate amplitude with width.
        floor = np.nanmin(scores, axis=1)
        half = floor + 0.5 * (peak - floor)
        fwhm = np.count_nonzero(scores >= half[:, None], axis=1) * step

        tied_span = heights[last_idx] - heights[first_max_idx]
        return peak.astype(np.float32), fwhm.astype(np.float32), tied_span.astype(np.float32)

    def _max_tied_span(self):
        """Widest a legitimately tied run can be, in metres.

        A run ends as soon as ANY band's rounded offset changes, and band b's
        offset moves one cell every ``along_track_resolution * H / (V * dt_b)``
        metres of height. The reference band never moves -- its delay is the
        epoch, so its offset is identically zero -- and is excluded.

        Takes the WIDEST tread over the bands in use rather than the narrowest,
        which is deliberately permissive: it can never reject a real tread, and
        it does not weaken the check, because a degenerate run spans the whole
        height grid (~21 km against ~1.2 km here). One ``height_step`` of slack
        covers the grid sampling. Falls back to all known bands when the config
        does not pin the band list, since the scene's bands are not visible here.
        """
        bands = list(getattr(self.config, "bands", None) or BAND_TIME_DELAYS)
        treads = [self.config.along_track_resolution * SPACECRAFT_ALTITUDE
                  / (ORBITAL_VELOCITY * BAND_TIME_DELAYS[b])
                  for b in bands if BAND_TIME_DELAYS.get(b, 0) > 0]
        if not treads:                      # only the epoch band: nothing moves
            return float("inf")
        return max(treads) + self.config.height_step