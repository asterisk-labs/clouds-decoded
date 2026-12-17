"""Dump Python refocus and refl2prop intermediates for parity checks."""
import os
import sys
import time

import numpy as np


def load_scene(golden: str):
    from rasterio.crs import CRS
    from rasterio.transform import Affine

    from clouds_decoded.constants import BANDS
    from clouds_decoded.data import Sentinel2Scene

    meta = {}
    with open(f"{golden}/meta.txt") as f:
        for line in f:
            k, _, v = line.rstrip("\n").partition(" ")
            meta[k] = v
    x0, y0 = float(meta["x0"]), float(meta["y0"])
    crs = CRS.from_epsg(int(meta["epsg"]))
    bands = {b: np.load(f"{golden}/bands/{b}.npy") for b in BANDS}
    fps = {b: np.load(f"{golden}/footprints/{b}.npy") for b in BANDS}
    offsets = {k[len("offset_"):]: float(v) for k, v in meta.items() if k.startswith("offset_")}
    scene = Sentinel2Scene(
        bands=bands, footprints=fps,
        sun_zenith=float(meta["sun_zenith"]), sun_azimuth=float(meta["sun_azimuth"]),
        view_zenith=float(meta["view_zenith"]), view_azimuth=float(meta["view_azimuth"]),
        image_azimuth=float(meta["image_azimuth"]), latitude=float(meta["latitude"]),
        longitude=float(meta["longitude"]), orbit_type=meta["orbit_type"], crs=crs,
        transform=Affine(10, 0, x0, 0, -10, y0),
        quantification_value=float(meta["quantification_value"]), radio_add_offset=offsets)
    return scene, crs, x0, y0


def main() -> None:
    import torch
    from rasterio.transform import Affine

    from clouds_decoded.constants import BANDS
    from clouds_decoded.data import AlbedoData, AlbedoMetadata, CloudHeightGridData
    from clouds_decoded.modules.refl2prop.config import Refl2PropConfig
    from clouds_decoded.modules.refl2prop.processor import CloudPropertyInverter
    from clouds_decoded.modules.refocus.config import RefocusConfig
    from clouds_decoded.modules.refocus.processor import RefocusProcessor

    golden, out = sys.argv[1], sys.argv[2]
    native = []
    if "--native" in sys.argv:
        native = sys.argv[sys.argv.index("--native") + 1].split(",")
    os.makedirs(f"{out}/refocused", exist_ok=True)

    scene, crs, x0, y0 = load_scene(golden)
    height = np.load(f"{golden}/outputs/cloud_height.npy").astype(np.float32)
    hdata = CloudHeightGridData(data=height, transform=Affine(60, 0, x0, 0, -60, y0), crs=crs)

    for b in native:
        os.makedirs(f"{out}/native", exist_ok=True)
        r = RefocusProcessor(RefocusConfig(bands=[b], output_resolution=None)).process(scene, hdata)
        np.save(f"{out}/native/{b}.npy", np.asarray(r.bands[b].data if hasattr(r.bands[b], "data") else r.bands[b]))
        print("native", b, flush=True)

    t = time.perf_counter()
    ref = RefocusProcessor(RefocusConfig()).process(scene, hdata)
    print(f"refocus {time.perf_counter() - t:.1f} s", flush=True)
    for b in RefocusConfig().bands:
        v = ref.bands[b]
        a = np.asarray(v.data if hasattr(v, "data") else v)
        np.save(f"{out}/refocused/{b}.npy", a)
        print("refocused", b, a.dtype, a.shape, flush=True)
    if "--skip-props" in sys.argv:
        return

    albedo = np.load(f"{golden}/outputs/albedo.npy").astype(np.float32)
    adata = AlbedoData(data=albedo, transform=Affine(300, 0, x0, 0, -300, y0), crs=crs,
                       metadata=AlbedoMetadata(band_names=sorted(BANDS)))
    inv = CloudPropertyInverter(Refl2PropConfig())
    feats, o0, o1 = [], [], []

    class Capture(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, return_uncertainty=False):
            feats.append(x.cpu().numpy())
            p, u = self.m(x, return_uncertainty=True)
            o0.append(p.cpu().numpy())
            o1.append(u.cpu().numpy())
            return (p, u) if return_uncertainty else p

    inv.model = Capture(inv.model)
    t = time.perf_counter()
    res = inv.process(ref, hdata, albedo_data=adata)
    print(f"refl2prop {time.perf_counter() - t:.1f} s", flush=True)
    np.save(f"{out}/features.npy", np.concatenate(feats))
    np.save(f"{out}/out0.npy", np.concatenate(o0))
    np.save(f"{out}/out1.npy", np.concatenate(o1))
    np.save(f"{out}/properties.npy", res.data.astype(np.float32))
    print("properties", res.data.dtype, res.data.shape, flush=True)


if __name__ == "__main__":
    main()
