"""Export YOLOE-26 and Depth Anything V2 Metric to OpenVINO IR format."""

import argparse
import os
import shutil


def export_yoloe(model_names: list[str], out_dir: str) -> None:
    from ultralytics import YOLOE

    os.makedirs(out_dir, exist_ok=True)
    for name in model_names:
        print(f"Exporting {name} to OpenVINO IR...")
        model = YOLOE(name)
        exported = model.export(format="openvino", half=False)
        dest = os.path.join(out_dir, os.path.basename(str(exported)))
        if os.path.abspath(str(exported)) != os.path.abspath(dest):
            if os.path.exists(dest):
                shutil.rmtree(dest)
            shutil.move(str(exported), dest)
        print(f"Saved OpenVINO model -> {dest}")


def export_depth(model_id: str, out_dir: str) -> None:
    from optimum.intel import OVModelForDepthEstimation
    from transformers import AutoImageProcessor

    dest = os.path.join(out_dir, "ov_depth_metric_small")
    os.makedirs(dest, exist_ok=True)
    print(f"Exporting {model_id} to OpenVINO IR...")
    ov_model = OVModelForDepthEstimation.from_pretrained(model_id, export=True)
    processor = AutoImageProcessor.from_pretrained(model_id)
    ov_model.save_pretrained(dest)
    processor.save_pretrained(dest)
    print(f"Saved OpenVINO depth model -> {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export STIM models to OpenVINO IR")
    parser.add_argument("--out-dir", default="models/openvino")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yoloe-26n-seg-pf.pt", "yoloe-26s-seg.pt"],
    )
    parser.add_argument(
        "--depth-model",
        default="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    )
    parser.add_argument("--skip-depth", action="store_true")
    args = parser.parse_args()

    export_yoloe(args.models, args.out_dir)
    if not args.skip_depth:
        export_depth(args.depth_model, args.out_dir)


if __name__ == "__main__":
    main()
