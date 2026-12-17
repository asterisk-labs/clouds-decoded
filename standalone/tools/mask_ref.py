"""Compare cloud mask intermediates with Python, one stage at a time."""
import sys
import time

import numpy as np

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]


def read_meta(golden):
    meta = {}
    with open(f"{golden}/meta.txt") as f:
        for line in f:
            k, _, v = line.rstrip("\n").partition(" ")
            meta[k] = v
    return meta


def step_stack(golden, dump):
    from skimage.transform import resize
    from clouds_decoded.data.band import Sentinel2Band

    meta = read_meta(golden)
    q = float(meta["quantification_value"])
    stack = np.load(f"{dump}/stack.npy", mmap_mode="r")
    target = stack.shape[1:]
    for b, name in enumerate(BANDS):
        dn = np.load(f"{golden}/bands/{name}.npy")
        off = float(meta.get(f"offset_{name}", 0.0))
        band = Sentinel2Band(name=name, data=dn).to_reflectance(off, q)
        raw = band.data
        if raw.shape == target:
            ref = raw.astype(np.float32)
        else:
            ref = resize(raw, target, preserve_range=True, order=1).astype(np.float32)
        got = np.asarray(stack[b])
        d = np.abs(ref.astype(np.float64) - got)
        print(f"{name}: {raw.shape} -> {target} identical {np.mean(ref == got) * 100:.6f}%  max |diff| {d.max():.3g}",
              flush=True)


def step_windows(dump):
    from clouds_decoded.sliding_window import _WindowDataset

    stack = np.load(f"{dump}/stack.npy", mmap_mode="r")
    _, H, W = stack.shape
    n_wi, n_wj = (H + 169) // 170, (W + 169) // 170
    ds = _WindowDataset(stack, [(i, j) for i in range(n_wi) for j in range(n_wj)], 170, 512, 512, 0)
    wins = np.load(f"{dump}/windows.npy")
    for k, wid in enumerate(np.load(f"{dump}/window_ids.npy")):
        ref = ds[int(wid)][0].numpy()
        print(f"window {wid} (i={wid // n_wj}, j={wid % n_wj}): identical {np.array_equal(ref, wins[k])}")


def _python_probs(stack, model_fn, batch_size=8, device="cuda"):
    from clouds_decoded.sliding_window import SlidingWindowInference

    swi = SlidingWindowInference(window_size=512, overlap=512 - 170, context_pad=0, batch_size=batch_size,
                                 device=device)
    return swi(stack, model_fn, n_output_channels=4)


def step_merge(dump, with_model=False):
    import torch
    import torch.nn.functional as F

    stack = np.load(f"{dump}/stack.npy")
    logits = torch.from_numpy(np.load(f"{dump}/logits.npy"))
    state = {"k": 0, "maxdiff": [], "model": None}
    if with_model:
        from clouds_decoded.modules.cloud_mask.config import CloudMaskConfig
        from clouds_decoded.modules.cloud_mask.processor import CloudMaskProcessor
        p = CloudMaskProcessor(CloudMaskConfig())
        p._load_model()
        state["model"] = p.model

    def model_fn(x):
        n = x.shape[0]
        lg = logits[state["k"]: state["k"] + n].to(x.device)
        if state["model"] is not None:
            with torch.no_grad():
                ref = state["model"](x).logits
            d = (ref - lg).abs().amax(dim=(1, 2, 3)).cpu().numpy()
            state["maxdiff"].extend(d.tolist())
        state["k"] += n
        up = F.interpolate(lg, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return F.softmax(up, dim=1)

    t = time.time()
    probs = _python_probs(stack, model_fn)
    print(f"python sliding window {time.time() - t:.1f} s, windows {state['k']}")
    got = np.load(f"{dump}/probs.npy")
    d = np.abs(probs - got)
    print(f"probs identical {np.mean(probs == got) * 100:.6f}%  max |diff| {d.max():.3g}  mean {d.mean():.3g}")
    print(f"argmax identical {np.mean(probs.argmax(0) == got.argmax(0)) * 100:.6f}%")
    if state["maxdiff"]:
        md = np.array(state["maxdiff"])
        print(f"logits max |torch fp32 - trt| per window: median {np.median(md):.4g} p99 {np.percentile(md, 99):.4g}"
              f" max {md.max():.4g} (window {md.argmax()})")
        np.save(f"{dump}/logit_maxdiff.npy", md)


def python_post(probs, radius=50, threshold=0.2, classes=(1, 2)):
    from clouds_decoded.modules.cloud_mask.config import CloudMaskConfig
    from clouds_decoded.modules.cloud_mask.processor import CloudMaskProcessor

    cfg = CloudMaskConfig(shadow_reclassify_radius=radius)
    proc = CloudMaskProcessor.__new__(CloudMaskProcessor)
    proc.config = cfg
    categorical = np.argmax(probs, axis=0).astype(np.uint8)
    pre = categorical.copy()
    categorical = proc._reclassify_embedded_shadow(categorical)
    reclassified = categorical != pre
    cloud_prob = sum(probs[c] for c in classes if c < probs.shape[0])
    binary = (cloud_prob > threshold).astype(np.uint8)
    binary[reclassified] = 1
    return binary, pre, reclassified


def step_post(dump):
    probs = np.load(f"{dump}/probs.npy")
    binary, pre, reclassified = python_post(probs)
    cat = np.load(f"{dump}/categorical.npy")
    print(f"categorical identical {np.mean(cat == pre) * 100:.6f}%")
    got = np.load(f"{dump}/cloud_mask.npy")
    print(f"reclassified pixels {int(reclassified.sum())}")
    print(f"binary identical {np.mean(binary == got) * 100:.6f}%  ({int((binary != got).sum())} pixels differ)")


def step_probs_python(golden, dump):
    import torch
    import torch.nn.functional as F
    from clouds_decoded.modules.cloud_mask.config import CloudMaskConfig
    from clouds_decoded.modules.cloud_mask.processor import CloudMaskProcessor

    p = CloudMaskProcessor(CloudMaskConfig())
    p._load_model()
    stack = np.load(f"{dump}/stack.npy")

    def model_fn(x):
        with torch.no_grad():
            lg = p.model(x).logits
            return F.softmax(F.interpolate(lg, size=x.shape[-2:], mode="bilinear", align_corners=False), dim=1)

    t = time.time()
    probs = _python_probs(stack, model_fn)
    print(f"python inference {time.time() - t:.1f} s")
    np.save(f"{dump}/probs_py.npy", probs)
    binary, _, _ = python_post(probs)
    np.save(f"{dump}/cloud_mask_py.npy", binary)
    ref = np.load(f"{golden}/outputs/cloud_mask.npy")
    print(f"python rerun vs golden mask identical {np.mean(binary == ref) * 100:.6f}%")


def main():
    golden, dump, step = sys.argv[1], sys.argv[2], sys.argv[3]
    if step == "stack":
        step_stack(golden, dump)
    elif step == "windows":
        step_windows(dump)
    elif step == "merge":
        step_merge(dump, with_model="--model" in sys.argv[4:])
    elif step == "post":
        step_post(dump)
    elif step == "probs-python":
        step_probs_python(golden, dump)
    else:
        sys.exit(f"mask_ref: unknown step {step}")


if __name__ == "__main__":
    main()
