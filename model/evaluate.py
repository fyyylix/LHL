import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train import IMAGENET_MEAN, IMAGENET_STD, PadToSquare, load_model, load_model_metadata, predict_image


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_CSV = BASE_DIR / "outputs" / "predictions.csv"


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            PadToSquare(fill=255),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def evaluate_labeled_dir(
    model: torch.nn.Module,
    device: torch.device,
    test_dir: str,
    batch_size: int = 16,
    image_size: int = 224,
) -> Dict[str, float]:
    dataset = datasets.ImageFolder(test_dir, transform=build_eval_transform(image_size))

    required = {"fv_loop", "not_fv_loop", "table"}
    if not required.issubset(set(dataset.classes)):
        raise ValueError(
            f"Expected class folders {sorted(required)}. Found: {dataset.classes}"
        )

    class_names = dataset.classes
    num_classes = len(class_names)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            targets = labels.to(device)

            logits = model(images)
            preds = torch.argmax(logits, dim=1)

            for target, pred in zip(targets.cpu().tolist(), preds.cpu().tolist()):
                confusion[int(target), int(pred)] += 1

    total = int(confusion.sum().item())
    accuracy = float(torch.trace(confusion).item() / max(total, 1))

    per_class_precision = []
    per_class_recall = []
    per_class_f1 = []
    for class_idx in range(num_classes):
        tp = int(confusion[class_idx, class_idx].item())
        fp = int(confusion[:, class_idx].sum().item()) - tp
        fn = int(confusion[class_idx, :].sum().item()) - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
        per_class_precision.append(precision)
        per_class_recall.append(recall)
        per_class_f1.append(f1)

    return {
        "total": total,
        "accuracy": accuracy,
        "macro_precision": float(sum(per_class_precision) / len(per_class_precision)),
        "macro_recall": float(sum(per_class_recall) / len(per_class_recall)),
        "macro_f1": float(sum(per_class_f1) / len(per_class_f1)),
        "balanced_accuracy": float(sum(per_class_recall) / len(per_class_recall)),
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "confusion_matrix": confusion.tolist(),
    }


def iter_images(input_dir: Path) -> List[Path]:
    images: List[Path] = []
    for path in input_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            images.append(path)
    return sorted(images)


def predict_unlabeled_dir(
    model: torch.nn.Module,
    device: torch.device,
    input_dir: str,
    output_csv: str,
) -> int:
    image_paths = iter_images(Path(input_dir))
    if not image_paths:
        print(f"No images found in: {input_dir}")
        return 0

    rows: List[Tuple[str, str, float]] = []
    for path in image_paths:
        label, confidence = predict_image(str(path), model=model, device=device)
        rows.append((str(path), label, confidence))

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "prediction", "confidence"])
        writer.writerows(rows)

    print(f"Saved predictions for {len(rows)} images to: {out_path}")
    return len(rows)


def run_single_image(
    model: torch.nn.Module,
    device: torch.device,
    image_path: str,
) -> None:
    Image.open(image_path).convert("RGB")
    label, confidence = predict_image(image_path, model=model, device=device)
    print(f"Image: {image_path}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Separate evaluation for 3-class classifier: single image, labeled test set, or unlabeled folder"
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained .pth model")
    parser.add_argument("--device", type=str, default=None, help="cpu or cuda (default: auto)")
    parser.add_argument("--image_size", type=int, default=0, help="0 uses the model metadata image size")
    parser.add_argument("--batch_size", type=int, default=16)

    parser.add_argument("--image_path", type=str, default=None, help="Single image for one-off prediction")
    parser.add_argument(
        "--test_dir",
        type=str,
        default=None,
        help="Labeled test folder with class subdirs: fv_loop, not_fv_loop, and table",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Unlabeled image folder for batch inference",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=str(DEFAULT_OUTPUT_CSV),
        help="CSV path for --input_dir predictions",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, device = load_model(args.model_path, device=args.device)
    metadata = load_model_metadata(args.model_path)
    image_size = args.image_size or int(metadata.get("image_size", 224))

    executed = False

    if args.image_path:
        run_single_image(model, device, args.image_path)
        executed = True

    if args.test_dir:
        metrics = evaluate_labeled_dir(
            model=model,
            device=device,
            test_dir=args.test_dir,
            batch_size=args.batch_size,
            image_size=image_size,
        )
        print("\nLabeled test evaluation")
        print(
            f"total={metrics['total']}, "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, "
            f"macro_precision={metrics['macro_precision']:.4f}, "
            f"macro_recall={metrics['macro_recall']:.4f}, "
            f"balanced_accuracy={metrics['balanced_accuracy']:.4f}"
        )
        print("Confusion matrix (rows=true, cols=pred):")
        for row in metrics["confusion_matrix"]:
            print(row)
        executed = True

    if args.input_dir:
        predict_unlabeled_dir(
            model=model,
            device=device,
            input_dir=args.input_dir,
            output_csv=args.output_csv,
        )
        executed = True

    if not executed:
        raise ValueError("Provide at least one of --image_path, --test_dir, or --input_dir")


if __name__ == "__main__":
    main()
