import argparse
from pathlib import Path

import torch

from model import FlipAverage, RawMatCNN


def export(checkpoint: str | Path, output: str | Path):
    loaded_checkpoint = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    model = RawMatCNN(num_outputs=loaded_checkpoint["num_outputs"], freeze_encoder=False)
    model.load_state_dict(loaded_checkpoint["state_dict"])
    model.eval()

    # The 8-way flip average is built into the exported graph, so the app gets it without code changes. It costs 8 network passes per photo instead of 1.
    if loaded_checkpoint.get("flip_average", False):
        model = FlipAverage(model).eval()

    # Example shapes: one whole image and its 16 patches. The model reads only the patches; "whole" stays an input so the app's input format does not change.
    whole = torch.randn(1, 3, 224, 224)
    patches = torch.randn(1, 16, 3, 224, 224)

    torch.onnx.export(
        model,
        (whole, patches),
        str(output),
        input_names=["whole", "patches"],
        output_names=["prediction"],
        dynamo=True,
        external_data=False,
        verify=True,
    )

    print(f"Exported: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
