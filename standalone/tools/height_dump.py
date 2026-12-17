"""Dump Python height intermediates for comparison with test_height."""
import os
import sys

import numpy as np
import torch


def main() -> None:
    safe, golden, out, wins = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    want = {tuple(int(v) for v in w.split(",")) for w in wins.split(";") if w}
    os.makedirs(out, exist_ok=True)

    import clouds_decoded.sliding_window as sw
    from clouds_decoded.data import Sentinel2Scene
    from clouds_decoded.modules.cloud_height_emulator.config import CloudHeightEmulatorConfig
    from clouds_decoded.modules.cloud_height_emulator.processor import CloudHeightEmulatorProcessor

    print("torch", torch.__version__, "cudnn.allow_tf32", torch.backends.cudnn.allow_tf32,
          "matmul.allow_tf32", torch.backends.cuda.matmul.allow_tf32, flush=True)

    captured = {}
    orig = sw.SlidingWindowInference._get_valid_indices

    def valid_indices(*a, **k):
        v = orig(*a, **k)
        captured["valid"] = v
        return v

    sw.SlidingWindowInference._get_valid_indices = staticmethod(valid_indices)

    cfg = CloudHeightEmulatorConfig()
    proc = CloudHeightEmulatorProcessor(cfg)
    proc._load_model()
    model = proc.model

    class Spy(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.batch = 0

        def forward(self, x):
            o = self.m(x)
            for k in range(x.shape[0]):
                i, j = captured["valid"][self.batch * cfg.batch_size + k]
                if (i, j) in want:
                    base = f"{out}/win_{i}_{j}"
                    np.save(f"{base}_x.npy", x[k].cpu().numpy())
                    np.save(f"{base}_reg.npy", o["regression"][k].cpu().numpy())
                    np.save(f"{base}_seg.npy", o["segmentation"][k].cpu().numpy())
                    tf32 = torch.backends.cudnn.allow_tf32
                    torch.backends.cudnn.allow_tf32 = False
                    with torch.no_grad():
                        r = self.m(x[k:k + 1])["regression"][0].cpu().numpy()
                    torch.backends.cudnn.allow_tf32 = tf32
                    np.save(f"{base}_reg_notf32.npy", r)
            self.batch += 1
            return o

    proc.model = Spy(model)

    scene = Sentinel2Scene()
    scene.read(safe)
    mask = np.load(f"{golden}/outputs/cloud_mask.npy")
    res10 = proc._process(scene, cloud_mask=mask)
    np.save(f"{out}/windows.npy", np.array(captured["valid"], dtype=np.int32))
    np.save(f"{out}/height10.npy", res10.data.astype(np.float32))
    res60 = res10.resample(cfg.output_resolution)
    np.save(f"{out}/cloud_height.npy", res60.data)
    ref = np.load(f"{golden}/outputs/cloud_height.npy")
    same = np.isnan(ref) == np.isnan(res60.data)
    both = ~np.isnan(ref) & ~np.isnan(res60.data)
    print(f"rerun vs golden: NaN equal {same.mean()*100:.4f}%,"
          f" max |diff| {np.abs(ref[both] - res60.data[both]).max():.4g}", flush=True)


if __name__ == "__main__":
    main()
