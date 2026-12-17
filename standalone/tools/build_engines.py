"""Build GPU-specific TensorRT plans from ONNX models."""
import sys
import time
from pathlib import Path

import tensorrt as trt

# FP16 for mask, PyTorch's Ampere TF32 for height, strict FP32 for properties
# and the albedo MLP (a full tile has 366 x 366 albedo pixels).
ENGINES = {
    "cloud_mask": ("fp16", (1, 13, 512, 512), (8, 13, 512, 512), (16, 13, 512, 512)),
    "height_emulator": ("tf32", (1, 8, 1280, 1280), (4, 8, 1280, 1280), (4, 8, 1280, 1280)),
    "refl2prop": ("fp32", (1, 27), (1 << 18, 27), (1 << 20, 27)),
    "albedo_datadriven": ("fp32", (1, 15), (1 << 17, 15), (1 << 18, 15)),
}


def build(onnx_path: Path, plan_path: Path, precision: str, shapes) -> None:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"build_engines: cannot parse {onnx_path}:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "fp32":
        config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    profile.set_shape("x", *shapes)
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"build_engines: engine build failed for {onnx_path}")
    plan_path.write_bytes(bytes(plan))


def main() -> None:
    onnx_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sys.argv[3:] or list(ENGINES)
    for name in names:
        precision, *shapes = ENGINES[name]
        t = time.perf_counter()
        build(onnx_dir / f"{name}.onnx", out_dir / f"{name}.plan", precision, shapes)
        print(f"{name}: {precision}, {time.perf_counter() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
