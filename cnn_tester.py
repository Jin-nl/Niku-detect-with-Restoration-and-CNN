import argparse
import csv
import pickle
from pathlib import Path
from typing import List, Sequence, Tuple

from PIL import Image, ImageOps

import torch
from torchvision import transforms

from models.cnn_classifier import load_classifier
from models.restoration_model import load_restoration_model


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_project_root() -> Path:
    return Path(__file__).resolve().parent


def list_test_images(test_root: Path) -> List[Path]:
    return sorted(path for path in test_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def build_transform(image_size: int, mean: Sequence[float], std: Sequence[float]) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def restore_image(
    image: Image.Image,
    model: torch.nn.Module,
    image_size: int,
    device: torch.device,
    amp_enabled: bool,
) -> Image.Image:
    preprocess = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
    tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            restored = model(tensor).clamp(0.0, 1.0)
    return transforms.ToPILImage()(restored.squeeze(0).cpu())


def classify_image(
    image: Image.Image,
    model: torch.nn.Module,
    transform: transforms.Compose,
    class_names: Sequence[str],
    device: torch.device,
    amp_enabled: bool,
    tta: bool = True,
) -> Tuple[str, float]:
    variants = [image]
    if tta:
        variants.append(ImageOps.mirror(image))

    tensor = torch.stack([transform(variant) for variant in variants]).to(device)
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).mean(dim=0)

    predicted_index = int(torch.argmax(probabilities).item())
    return class_names[predicted_index], float(probabilities[predicted_index].item())


def run_cnn_tester(
    classifier_checkpoint: Path,
    restoration_checkpoint: Path,
    test_root: Path,
    predictions_csv: Path,
    control_pickle: Path,
    results_pickle: Path,
    tta: bool = True,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    classifier_model, classifier_meta = load_classifier(classifier_checkpoint, device=device)
    class_names = classifier_meta["class_names"]
    transform = build_transform(
        image_size=int(classifier_meta["image_size"]),
        mean=classifier_meta["mean"],
        std=classifier_meta["std"],
    )
    restoration_model, restoration_meta = load_restoration_model(restoration_checkpoint, device=device)

    image_paths = list_test_images(test_root)
    true_labels: List[str] = []
    predicted_labels: List[str] = []
    predictions_csv.parent.mkdir(parents=True, exist_ok=True)

    with predictions_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["image_path", "true_class", "predicted_class", "confidence"],
        )
        writer.writeheader()

        for image_path in image_paths:
            true_class = image_path.parent.name
            image = Image.open(image_path).convert("RGB")
            processed_image = restore_image(
                image=image,
                model=restoration_model,
                image_size=int(restoration_meta["image_size"]),
                device=device,
                amp_enabled=amp_enabled,
            )
            predicted_class, confidence = classify_image(
                image=processed_image,
                model=classifier_model,
                transform=transform,
                class_names=class_names,
                device=device,
                amp_enabled=amp_enabled,
                tta=tta,
            )
            true_labels.append(true_class)
            predicted_labels.append(predicted_class)
            writer.writerow(
                {
                    "image_path": image_path.relative_to(test_root).as_posix(),
                    "true_class": true_class,
                    "predicted_class": predicted_class,
                    "confidence": f"{confidence:.6f}",
                }
            )

    with control_pickle.open("wb") as control_handle:
        pickle.dump(true_labels, control_handle)
    with results_pickle.open("wb") as results_handle:
        pickle.dump(predicted_labels, results_handle)

    print("Mode: Restoration + CNN")
    print(f"Tested {len(image_paths)} images from: {test_root}")
    print(f"Saved predictions CSV to: {predictions_csv}")
    print(f"Saved control labels to: {control_pickle}")
    print(f"Saved predicted labels to: {results_pickle}")
    return predictions_csv


def build_arg_parser() -> argparse.ArgumentParser:
    project_root = find_project_root()
    parser = argparse.ArgumentParser(description="Test the trained CNN classifier on all noisy grilled meat images.")
    parser.add_argument("--classifier-checkpoint", type=Path, default=project_root / "models" / "cnn_classifier.pth")
    parser.add_argument("--restoration-checkpoint", type=Path, default=project_root / "models" / "restoration_model.pth")
    parser.add_argument("--test-root", type=Path, default=project_root / "dataset" / "niku_tsfn")
    parser.add_argument("--predictions-csv", type=Path, default=project_root / "results" / "predictions.csv")
    parser.add_argument("--control-pickle", type=Path, default=project_root / "results" / "cnn_tester_control.niku")
    parser.add_argument("--results-pickle", type=Path, default=project_root / "results" / "cnn_tester_results.niku")
    parser.add_argument("--disable-tta", action="store_true", help="Disable horizontal-flip test-time augmentation.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_cnn_tester(
        classifier_checkpoint=args.classifier_checkpoint,
        restoration_checkpoint=args.restoration_checkpoint,
        test_root=args.test_root,
        predictions_csv=args.predictions_csv,
        control_pickle=args.control_pickle,
        results_pickle=args.results_pickle,
        tta=not args.disable_tta,
    )


if __name__ == "__main__":
    main()
