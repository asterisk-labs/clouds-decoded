"""Dump Python bands, metadata and pipeline outputs as golden data."""
import json
import os
import sys

import numpy as np
import rasterio


def write_meta_txt(meta: dict, path: str) -> None:
    """Flat 'key value' lines; x0/y0 is the upper-left corner, offset_<band> the radiometric offset."""
    flat = {k: v for k, v in meta.items() if k not in ("transform", "radio_add_offset")}
    flat["x0"], flat["y0"] = meta["transform"][2], meta["transform"][5]
    for band, off in (meta["radio_add_offset"] or {}).items():
        flat[f"offset_{band}"] = off
    with open(path, "w") as f:
        for k, v in flat.items():
            f.write(f"{k} {v}\n")


def main() -> None:
    from clouds_decoded.data import Sentinel2Scene

    safe, out, run = sys.argv[1], sys.argv[2], sys.argv[3]
    for sub in ("bands", "footprints", "outputs"):
        os.makedirs(f"{out}/{sub}", exist_ok=True)
    sc = Sentinel2Scene()
    sc.read(safe)
    for b, v in sc.bands.items():
        a = np.asarray(v.data if hasattr(v, "data") else v)
        np.save(f"{out}/bands/{b}.npy", a)
        print("band", b, a.dtype, a.shape)
    for b, a in sc.footprints.items():
        a = np.asarray(a)
        np.save(f"{out}/footprints/{b}.npy", a)
        print("footprint", b, a.dtype, a.shape, np.unique(a)[:20])
    meta = dict(
        safe=safe, product_uri=sc.product_uri, epsg=sc.crs.to_epsg(), transform=list(sc.transform)[:6],
        sun_zenith=sc.sun_zenith, sun_azimuth=sc.sun_azimuth, view_zenith=sc.view_zenith,
        view_azimuth=sc.view_azimuth, image_azimuth=sc.image_azimuth, latitude=sc.latitude,
        longitude=sc.longitude, orbit_type=sc.orbit_type, sensing_time=str(sc.sensing_time),
        quantification_value=sc.quantification_value, radio_add_offset=sc.radio_add_offset)
    with open(f"{out}/meta.json", "w") as f:
        json.dump(meta, f, indent=1, default=str)
    write_meta_txt(meta, f"{out}/meta.txt")
    for name in ("cloud_mask", "cloud_height", "albedo", "properties"):
        with rasterio.open(f"{run}/{name}.tif") as ds:
            a = ds.read()
            a = a[0] if a.shape[0] == 1 else a
            np.save(f"{out}/outputs/{name}.npy", a)
            print("output", name, a.dtype, a.shape, ds.nodata, list(ds.transform)[:6])


if __name__ == "__main__":
    main()
