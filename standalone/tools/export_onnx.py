"""Export the pipeline networks to ONNX with a dynamic batch."""
import sys
from pathlib import Path

import torch

from clouds_decoded.modules.albedo_estimator.datadriven.config import NUM_INPUT_FEATURES, AlbedoModelConfig
from clouds_decoded.modules.albedo_estimator.datadriven.processor import DataDrivenAlbedoEstimator
from clouds_decoded.modules.cloud_height_emulator.config import CloudHeightEmulatorConfig
from clouds_decoded.modules.cloud_height_emulator.processor import CloudHeightEmulatorProcessor
from clouds_decoded.modules.cloud_mask.config import CloudMaskConfig
from clouds_decoded.modules.cloud_mask.processor import CloudMaskProcessor
from clouds_decoded.modules.refl2prop.config import Refl2PropConfig
from clouds_decoded.modules.refl2prop.processor import CloudPropertyInverter


class SegFormerLogits(torch.nn.Module):
    """SegFormer returning its 1/4-resolution logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).logits


class HeightEmulator(torch.nn.Module):
    """Normalization wrapper returning (height in metres, segmentation logits)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out["regression"], out["segmentation"]


class Refl2Prop(torch.nn.Module):
    """Inversion MLP returning (properties, uncertainty)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, return_uncertainty=True)


def cloud_mask():
    mask = CloudMaskProcessor(CloudMaskConfig(device="cpu"))
    mask._load_model()
    return SegFormerLogits(mask.model.eval()), (1, 13, 512, 512)


def height_emulator():
    height = CloudHeightEmulatorProcessor(CloudHeightEmulatorConfig(device="cpu"))
    height._load_model()
    return HeightEmulator(height.model.eval()), (1, 8, 1280, 1280)


def refl2prop():
    props = CloudPropertyInverter(Refl2PropConfig(), device="cpu")
    return Refl2Prop(props.model.eval()), (16, props.config.input_size)


def albedo_datadriven():
    # NormalizationWrapper around AlbedoNet: raw features in, band reflectance out (before the clip).
    albedo = DataDrivenAlbedoEstimator(AlbedoModelConfig(), device="cpu")
    return albedo.model.eval(), (16, NUM_INPUT_FEATURES)


NETS = {
    "cloud_mask": cloud_mask,
    "height_emulator": height_emulator,
    "refl2prop": refl2prop,
    "albedo_datadriven": albedo_datadriven,
}


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:] or list(NETS)
    for name in names:
        net, shape = NETS[name]()
        with torch.no_grad():
            example = torch.rand(*shape)
            sample = net(example)
            n_out = len(sample) if isinstance(sample, tuple) else 1
            outputs = [f"out{i}" for i in range(n_out)]
            torch.onnx.export(
                net, (example,), str(out / f"{name}.onnx"), input_names=["x"], output_names=outputs,
                dynamic_axes={"x": {0: "batch"}, **{o: {0: "batch"} for o in outputs}},
                opset_version=17, dynamo=False)
        print(f"{name}: {out / (name + '.onnx')}", flush=True)


if __name__ == "__main__":
    main()
