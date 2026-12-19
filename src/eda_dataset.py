from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def load_dataset_config(yaml_path: Path) -> dict:
    with yaml_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_class_names(config: dict) -> dict[int, str]:
    raw_names = config.get("names", [])
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(idx): str(name) for idx, name in raw_names.items()}
    raise ValueError(f"Unsupported 'names' format in data.yaml: {type(raw_names)}")


def inspect_split(data_dir: Path, split: str, class_names: dict[int, str]) -> dict:
    split_dir = data_dir / split
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    missing_labels = 0
    empty_labels = 0
    box_counts: Counter[int] = Counter()
    invalid_lines = 0

    for image_path in images:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels += 1
            continue

        lines = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            empty_labels += 1
            continue

        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                invalid_lines += 1
                continue
            class_id = int(parts[0])
            box_counts[class_id] += 1

    return {
        "split": split,
        "images": len(images),
        "missing_labels": missing_labels,
        "empty_labels": empty_labels,
        "invalid_lines": invalid_lines,
        "total_boxes": sum(box_counts.values()),
        "box_counts": box_counts,
        "class_names": class_names,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "raw"
    yaml_path = data_dir / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found at: {yaml_path}")

    config = load_dataset_config(yaml_path)
    class_names = resolve_class_names(config)

    print(f"Dataset config: {yaml_path}")
    print(f"Classes ({len(class_names)}):")
    for class_id in sorted(class_names):
        print(f"  {class_id}: {class_names[class_id]}")

    total_images = 0
    total_missing = 0
    total_empty = 0
    total_invalid = 0
    total_boxes = 0
    total_box_counts: Counter[int] = Counter()

    for split in SPLITS:
        stats = inspect_split(data_dir, split, class_names)
        total_images += stats["images"]
        total_missing += stats["missing_labels"]
        total_empty += stats["empty_labels"]
        total_invalid += stats["invalid_lines"]
        total_boxes += stats["total_boxes"]
        total_box_counts.update(stats["box_counts"])

        print(f"\n[{split}]")
        print(f"  Images:         {stats['images']}")
        print(f"  Missing labels: {stats['missing_labels']}")
        print(f"  Empty labels:   {stats['empty_labels']}")
        if stats["invalid_lines"]:
            print(f"  Invalid lines:  {stats['invalid_lines']}")
        print(f"  Total boxes:    {stats['total_boxes']}")
        print("  Boxes by class:")
        for class_id in sorted(class_names):
            print(f"    {class_names[class_id]:<12} {stats['box_counts'][class_id]}")

    print("\n[overall]")
    print(f"  Images:         {total_images}")
    print(f"  Missing labels: {total_missing}")
    print(f"  Empty labels:   {total_empty}")
    if total_invalid:
        print(f"  Invalid lines:  {total_invalid}")
    print(f"  Total boxes:    {total_boxes}")
    print("  Boxes by class:")
    for class_id in sorted(class_names):
        print(f"    {class_names[class_id]:<12} {total_box_counts[class_id]}")


if __name__ == "__main__":
    main()
