from pathlib import Path


DATASET_ROOT = Path("datasets/gestures")
SPLITS = ("train", "val", "test")


def main() -> None:
    for split in SPLITS:
        (DATASET_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
    print(f"Prepared YOLO dataset folders under: {DATASET_ROOT.resolve()}")


if __name__ == "__main__":
    main()
