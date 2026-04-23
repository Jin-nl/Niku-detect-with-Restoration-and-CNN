import argparse
import csv
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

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
    original_size = image.size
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
    restored_image = transforms.ToPILImage()(restored.squeeze(0).cpu())
    return restored_image.resize(original_size, Image.Resampling.BICUBIC)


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


def binary_dilate(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    result = mask.astype(bool)
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        result = np.zeros_like(result, dtype=bool)
        for row_offset in range(3):
            for col_offset in range(3):
                result |= padded[row_offset : row_offset + mask.shape[0], col_offset : col_offset + mask.shape[1]]
    return result


def binary_erode(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    result = mask.astype(bool)
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        next_result = np.ones_like(result, dtype=bool)
        for row_offset in range(3):
            for col_offset in range(3):
                next_result &= padded[row_offset : row_offset + mask.shape[0], col_offset : col_offset + mask.shape[1]]
        result = next_result
    return result


def binary_close(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    return binary_erode(binary_dilate(mask, iterations=iterations), iterations=iterations)


def extract_largest_component(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best_component: List[Tuple[int, int]] = []

    for row in range(height):
        for col in range(width):
            if not mask[row, col] or visited[row, col]:
                continue

            stack = [(row, col)]
            component: List[Tuple[int, int]] = []
            visited[row, col] = True

            while stack:
                current_row, current_col = stack.pop()
                component.append((current_row, current_col))
                for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    next_row = current_row + delta_row
                    next_col = current_col + delta_col
                    if 0 <= next_row < height and 0 <= next_col < width:
                        if mask[next_row, next_col] and not visited[next_row, next_col]:
                            visited[next_row, next_col] = True
                            stack.append((next_row, next_col))

            if len(component) > len(best_component):
                best_component = component

    output = np.zeros_like(mask, dtype=bool)
    for row, col in best_component:
        output[row, col] = True
    return output


def detect_main_object_bbox(image: Image.Image) -> Tuple[int, int, int, int]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = rgb.shape[:2]
    patch = max(2, min(height, width) // 10)

    corners = np.concatenate(
        [
            rgb[:patch, :patch].reshape(-1, 3),
            rgb[:patch, width - patch :].reshape(-1, 3),
            rgb[height - patch :, :patch].reshape(-1, 3),
            rgb[height - patch :, width - patch :].reshape(-1, 3),
        ],
        axis=0,
    )
    background_color = corners.mean(axis=0)
    color_distance = np.linalg.norm(rgb - background_color, axis=2)

    border_mask = np.zeros((height, width), dtype=bool)
    border_width = max(2, min(height, width) // 12)
    border_mask[:border_width, :] = True
    border_mask[-border_width:, :] = True
    border_mask[:, :border_width] = True
    border_mask[:, -border_width:] = True

    border_distances = color_distance[border_mask]
    threshold = max(float(border_distances.mean() + 2.0 * border_distances.std()), 0.10)
    threshold = min(threshold, 0.45)

    mask = color_distance > threshold
    mask = binary_close(mask, iterations=1)
    mask = binary_dilate(mask, iterations=1)
    mask = extract_largest_component(mask)

    coordinates = np.argwhere(mask)
    min_area = max(16, int(0.02 * height * width))
    if coordinates.size == 0 or len(coordinates) < min_area:
        margin_x = max(4, width // 8)
        margin_y = max(4, height // 8)
        return (margin_x, margin_y, width - margin_x, height - margin_y)

    top = int(coordinates[:, 0].min())
    left = int(coordinates[:, 1].min())
    bottom = int(coordinates[:, 0].max()) + 1
    right = int(coordinates[:, 1].max()) + 1

    pad_x = max(3, int((right - left) * 0.08))
    pad_y = max(3, int((bottom - top) * 0.08))
    left = max(0, left - pad_x)
    top = max(0, top - pad_y)
    right = min(width, right + pad_x)
    bottom = min(height, bottom + pad_y)
    return (left, top, right, bottom)


def draw_detection_overlay(
    image: Image.Image,
    bbox: Tuple[int, int, int, int],
    label: str,
    confidence: float,
) -> Image.Image:
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    left, top, right, bottom = bbox
    color = (38, 208, 124)
    line_width = max(2, min(6, max(image.size) // 100))
    draw.rectangle([left, top, right, bottom], outline=color, width=line_width)

    label_text = f"{label} {confidence:.1%}"
    text_bbox = draw.textbbox((0, 0), label_text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    text_left = left
    text_top = top - text_height - 8
    if text_top < 0:
        text_top = top + 4

    draw.rounded_rectangle(
        [text_left, text_top, text_left + text_width + 10, text_top + text_height + 6],
        radius=6,
        fill=color,
    )
    draw.text((text_left + 5, text_top + 3), label_text, fill=(12, 24, 18), font=font)
    return annotated


def load_inference_pipeline(
    classifier_checkpoint: Path,
    restoration_checkpoint: Path,
) -> Tuple[
    torch.device,
    bool,
    torch.nn.Module,
    Dict[str, object],
    transforms.Compose,
    torch.nn.Module,
    Dict[str, int],
]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    classifier_model, classifier_meta = load_classifier(classifier_checkpoint, device=device)
    transform = build_transform(
        image_size=int(classifier_meta["image_size"]),
        mean=classifier_meta["mean"],
        std=classifier_meta["std"],
    )
    restoration_model, restoration_meta = load_restoration_model(restoration_checkpoint, device=device)
    return (
        device,
        amp_enabled,
        classifier_model,
        classifier_meta,
        transform,
        restoration_model,
        restoration_meta,
    )


def predict_single_image(
    image_path: Path,
    classifier_checkpoint: Path,
    restoration_checkpoint: Path,
    restored_output: Optional[Path] = None,
    annotated_output: Optional[Path] = None,
    tta: bool = True,
) -> Dict[str, object]:
    (
        device,
        amp_enabled,
        classifier_model,
        classifier_meta,
        transform,
        restoration_model,
        restoration_meta,
    ) = load_inference_pipeline(
        classifier_checkpoint=classifier_checkpoint,
        restoration_checkpoint=restoration_checkpoint,
    )

    image = Image.open(image_path).convert("RGB")
    restored_image = restore_image(
        image=image,
        model=restoration_model,
        image_size=int(restoration_meta["image_size"]),
        device=device,
        amp_enabled=amp_enabled,
    )

    if restored_output is not None:
        restored_output.parent.mkdir(parents=True, exist_ok=True)
        restored_image.save(restored_output)

    bbox = detect_main_object_bbox(restored_image)
    crop = restored_image.crop(bbox)
    predicted_class, confidence = classify_image(
        image=crop,
        model=classifier_model,
        transform=transform,
        class_names=classifier_meta["class_names"],
        device=device,
        amp_enabled=amp_enabled,
        tta=tta,
    )

    annotated_image = draw_detection_overlay(image, bbox, predicted_class, confidence)
    if annotated_output is not None:
        annotated_output.parent.mkdir(parents=True, exist_ok=True)
        annotated_image.save(annotated_output)

    return {
        "image_path": image_path,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "restored_output": restored_output,
        "annotated_output": annotated_output,
        "bbox": bbox,
        "device": str(device),
    }


def run_cnn_tester(
    classifier_checkpoint: Path,
    restoration_checkpoint: Path,
    test_root: Path,
    predictions_csv: Path,
    control_pickle: Path,
    results_pickle: Path,
    tta: bool = True,
) -> Path:
    (
        device,
        amp_enabled,
        classifier_model,
        classifier_meta,
        transform,
        restoration_model,
        restoration_meta,
    ) = load_inference_pipeline(
        classifier_checkpoint=classifier_checkpoint,
        restoration_checkpoint=restoration_checkpoint,
    )
    class_names = classifier_meta["class_names"]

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
    parser = argparse.ArgumentParser(description="Run grilled meat restoration + classification on a folder or a single image.")
    parser.add_argument("--classifier-checkpoint", type=Path, default=project_root / "models" / "cnn_classifier.pth")
    parser.add_argument("--restoration-checkpoint", type=Path, default=project_root / "models" / "restoration_model.pth")
    parser.add_argument("--image-path", type=Path, help="Optional single image to restore and classify.")
    parser.add_argument(
        "--restored-output",
        type=Path,
        default=project_root / "results" / "single_image_restored.png",
        help="Where to save the restored image when using --image-path.",
    )
    parser.add_argument(
        "--annotated-output",
        type=Path,
        default=project_root / "results" / "single_image_detected.png",
        help="Where to save the YOLO-like detected image when using --image-path.",
    )
    parser.add_argument("--test-root", type=Path, default=project_root / "dataset" / "niku_tsfn")
    parser.add_argument("--predictions-csv", type=Path, default=project_root / "results" / "predictions.csv")
    parser.add_argument("--control-pickle", type=Path, default=project_root / "results" / "cnn_tester_control.niku")
    parser.add_argument("--results-pickle", type=Path, default=project_root / "results" / "cnn_tester_results.niku")
    parser.add_argument("--disable-tta", action="store_true", help="Disable horizontal-flip test-time augmentation.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.image_path is not None:
        result = predict_single_image(
            image_path=args.image_path,
            classifier_checkpoint=args.classifier_checkpoint,
            restoration_checkpoint=args.restoration_checkpoint,
            restored_output=args.restored_output,
            annotated_output=args.annotated_output,
            tta=not args.disable_tta,
        )
        print("Mode: Single image")
        print(f"Image: {result['image_path']}")
        print(f"Predicted class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.6f}")
        print(f"Bounding box: {result['bbox']}")
        print(f"Restored image saved to: {result['restored_output']}")
        print(f"Annotated image saved to: {result['annotated_output']}")
        print(f"Device: {result['device']}")
        return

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
