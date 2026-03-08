import argparse
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image

import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, models as tv_models, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def find_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_existing_dir(project_root: Path, candidates: Sequence[str]) -> Path:
    for candidate in candidates:
        path = project_root / candidate
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not resolve any of: {candidates}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AddGaussianNoise:
    def __init__(self, std: float = 0.03, p: float = 0.5) -> None:
        self.std = std
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return tensor
        return (tensor + torch.randn_like(tensor) * self.std).clamp(0.0, 1.0)


class ClassificationSubset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str, int]], transform: transforms.Compose) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, target = self.samples[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), target


def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    # Training augmentations are intentionally noise-heavy to improve robustness on bad camera images.
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.35),
            transforms.ToTensor(),
            AddGaussianNoise(std=0.03, p=0.5),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def build_model(architecture: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if architecture == "resnet18":
        try:
            weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            model = tv_models.resnet18(weights=weights)
        except Exception as exc:
            print(f"Warning: failed to load pretrained ResNet18 weights ({exc}). Falling back to random init.")
            model = tv_models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))
        return model

    if architecture == "efficientnet_b0":
        try:
            weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            model = tv_models.efficientnet_b0(weights=weights)
        except Exception as exc:
            print(f"Warning: failed to load pretrained EfficientNet-B0 weights ({exc}). Falling back to random init.")
            model = tv_models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported architecture: {architecture}")


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, amp_enabled: bool) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_predictions: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            predictions = torch.argmax(logits, dim=1)
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_items += batch_size
            all_predictions.extend(predictions.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    macro_f1 = f1_score(all_targets, all_predictions, average="macro", zero_division=0)
    accuracy = sum(int(p == t) for p, t in zip(all_predictions, all_targets)) / max(len(all_targets), 1)
    return {
        "loss": total_loss / max(total_items, 1),
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "targets": all_targets,
        "predictions": all_predictions,
    }


def save_checkpoint(
    model: nn.Module,
    save_path: Path,
    class_names: Sequence[str],
    image_size: int,
    architecture: str,
    best_val_f1: float,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": list(class_names),
            "image_size": image_size,
            "architecture": architecture,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "best_val_f1": best_val_f1,
        },
        save_path,
    )


def load_classifier(checkpoint_path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    architecture = checkpoint.get("architecture", "resnet18")
    image_size = int(checkpoint.get("image_size", 224))
    model = build_model(architecture, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    metadata = {
        "class_names": class_names,
        "image_size": image_size,
        "mean": tuple(checkpoint.get("mean", IMAGENET_MEAN)),
        "std": tuple(checkpoint.get("std", IMAGENET_STD)),
        "architecture": architecture,
    }
    return model, metadata


def train_classifier(
    dataset_dir: Path,
    save_path: Path,
    architecture: str = "resnet18",
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-4,
    image_size: int = 224,
    val_split: float = 0.2,
    early_stopping_patience: int = 6,
    num_workers: int = 0,
    seed: int = 42,
    pretrained: bool = True,
) -> None:
    # A stratified split keeps validation representative while transfer learning handles the small dataset regime.
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    base_dataset = datasets.ImageFolder(root=str(dataset_dir))
    class_names = base_dataset.classes
    indices = list(range(len(base_dataset.samples)))
    targets = [sample[1] for sample in base_dataset.samples]
    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_split,
        stratify=targets,
        random_state=seed,
    )

    train_transform, eval_transform = build_transforms(image_size=image_size)
    train_samples = [base_dataset.samples[index] for index in train_indices]
    val_samples = [base_dataset.samples[index] for index in val_indices]
    train_dataset = ClassificationSubset(train_samples, train_transform)
    val_dataset = ClassificationSubset(val_samples, eval_transform)

    class_counter = Counter(target for _, target in train_samples)
    class_weights = torch.tensor(
        [len(train_samples) / (len(class_names) * class_counter[class_index]) for class_index in range(len(class_names))],
        dtype=torch.float32,
        device=device,
    )
    sample_weights = torch.tensor([class_weights[target].item() for _, target in train_samples], dtype=torch.double)
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    loader_kwargs = {"num_workers": num_workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **loader_kwargs)

    model = build_model(architecture=architecture, num_classes=len(class_names), pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )
    scaler = GradScaler(enabled=amp_enabled)

    best_val_f1 = 0.0
    patience_counter = 0

    print(
        f"Training classifier on {device} with {len(train_dataset)} train images and "
        f"{len(val_dataset)} val images. Classes: {class_names}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_items = 0

        for images, targets_batch in train_loader:
            images = images.to(device, non_blocking=True)
            targets_batch = targets_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets_batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size_actual = images.size(0)
            running_loss += loss.item() * batch_size_actual
            total_items += batch_size_actual

        train_loss = running_loss / max(total_items, 1)
        val_metrics = evaluate(model, val_loader, criterion, device, amp_enabled)
        scheduler.step(val_metrics["macro_f1"])

        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_f1={val_metrics['macro_f1']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            patience_counter = 0
            save_checkpoint(
                model=model,
                save_path=save_path,
                class_names=class_names,
                image_size=image_size,
                architecture=architecture,
                best_val_f1=best_val_f1,
            )
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print("Early stopping triggered for classifier.")
                break

    print(f"Best classifier validation macro F1: {best_val_f1:.4f}")
    print(f"Saved checkpoint to: {save_path}")

    best_model, metadata = load_classifier(save_path, device=device)
    final_metrics = evaluate(best_model, val_loader, criterion, device, amp_enabled)
    report = classification_report(
        final_metrics["targets"],
        final_metrics["predictions"],
        target_names=metadata["class_names"],
        digits=4,
        zero_division=0,
    )
    print("Validation classification report for best checkpoint:")
    print(report)


def build_arg_parser() -> argparse.ArgumentParser:
    project_root = find_project_root()
    parser = argparse.ArgumentParser(description="Train a CNN classifier for grilled meat images.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=resolve_existing_dir(
            project_root,
            [
                "dataset/niku_exre",
                "niku_exre",
            ],
        ),
    )
    parser.add_argument("--save-path", type=Path, default=project_root / "models" / "cnn_classifier.pth")
    parser.add_argument("--architecture", choices=["resnet18", "efficientnet_b0"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train_classifier(
        dataset_dir=args.dataset_dir,
        save_path=args.save_path,
        architecture=args.architecture,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        val_split=args.val_split,
        early_stopping_patience=args.early_stopping_patience,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
