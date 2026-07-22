import argparse
from pathlib import Path
from typing import Dict, List

import yaml
from ultralytics import YOLO


def load_data_config(config_path: Path) -> Dict:
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid dataset config: {config_path}")
    return config


def validate_data_config(config_path: Path) -> Dict:
    config = load_data_config(config_path)
    required_keys = ["path", "train", "val", "names"]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ValueError(f"Dataset config is missing keys: {', '.join(missing)}")

    dataset_root = Path(config["path"]).expanduser()
    train_path = dataset_root / config["train"]
    val_path = dataset_root / config["val"]
    names = config["names"]

    if not train_path.exists():
        raise FileNotFoundError(f"Training images path not found: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation images path not found: {val_path}")
    if not isinstance(names, list) or not names:
        raise ValueError("Dataset config 'names' must be a non-empty list")

    return config


def print_dataset_summary(config_path: Path) -> None:
    config = validate_data_config(config_path)
    dataset_root = Path(config["path"]).expanduser()
    names: List[str] = config["names"]

    print("YOLO Gesture Dataset")
    print(f"  Config: {config_path}")
    print(f"  Root:   {dataset_root}")
    print(f"  Train:  {dataset_root / config['train']}")
    print(f"  Val:    {dataset_root / config['val']}")
    test_value = config.get("test")
    if test_value:
        print(f"  Test:   {dataset_root / test_value}")
    print(f"  Classes ({len(names)}): {', '.join(names)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and manage a custom YOLO gesture model.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary_parser = subparsers.add_parser("summary", help="Validate and print dataset config summary.")
    summary_parser.add_argument("--data", required=True, help="Path to YOLO dataset YAML file.")

    train_parser = subparsers.add_parser("train", help="Train a YOLO gesture detection model.")
    train_parser.add_argument("--data", required=True, help="Path to YOLO dataset YAML file.")
    train_parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO checkpoint to fine-tune.")
    train_parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    train_parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    train_parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    train_parser.add_argument("--device", default="cpu", help="Training device, for example 'cpu', 'mps', or '0'.")
    train_parser.add_argument("--project", default="runs/gesture_yolo", help="Output project directory.")
    train_parser.add_argument("--name", default="train", help="Run name under the project directory.")
    train_parser.add_argument("--workers", type=int, default=2, help="Dataloader worker count.")
    train_parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")

    val_parser = subparsers.add_parser("val", help="Validate a trained YOLO gesture model.")
    val_parser.add_argument("--data", required=True, help="Path to YOLO dataset YAML file.")
    val_parser.add_argument("--model", required=True, help="Path to a trained YOLO weights file.")
    val_parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    val_parser.add_argument("--device", default="cpu", help="Validation device.")

    export_parser = subparsers.add_parser("export", help="Export trained YOLO gesture weights.")
    export_parser.add_argument("--model", required=True, help="Path to a trained YOLO weights file.")
    export_parser.add_argument("--format", default="onnx", help="Export format, for example onnx or torchscript.")
    export_parser.add_argument("--imgsz", type=int, default=640, help="Export image size.")
    export_parser.add_argument("--device", default="cpu", help="Export device.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "summary":
        print_dataset_summary(Path(args.data))
        return

    if args.command == "train":
        print_dataset_summary(Path(args.data))
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=args.project,
            name=args.name,
            workers=args.workers,
            patience=args.patience,
        )
        return

    if args.command == "val":
        print_dataset_summary(Path(args.data))
        model = YOLO(args.model)
        model.val(
            data=args.data,
            imgsz=args.imgsz,
            device=args.device,
        )
        return

    if args.command == "export":
        model = YOLO(args.model)
        model.export(
            format=args.format,
            imgsz=args.imgsz,
            device=args.device,
        )
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
