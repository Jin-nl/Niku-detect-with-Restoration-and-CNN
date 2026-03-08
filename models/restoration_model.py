import argparse
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image

import torch
from torch import nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


IMAGE_ID_PATTERN = re.compile(r"im(\d+)", re.IGNORECASE)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_existing_dir(project_root: Path, candidates: Sequence[str]) -> Path:
    for candidate in candidates:
        path = project_root / candidate
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not resolve any of: {candidates}")


def list_image_files(directory: Path) -> List[Path]:
    return sorted(
        path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def extract_image_key(path: Path) -> str:
    match = IMAGE_ID_PATTERN.search(path.stem)
    return match.group(1) if match else path.stem


def build_restoration_pairs(input_dir: Path, target_dir: Path) -> List[Tuple[Path, Path]]:
    # The restoration dataset names differ between noisy and clean folders,
    # so we pair files by shared image id and stable sorted order inside each group.
    input_groups: Dict[str, List[Path]] = defaultdict(list)
    target_groups: Dict[str, List[Path]] = defaultdict(list)

    for path in list_image_files(input_dir):
        input_groups[extract_image_key(path)].append(path)
    for path in list_image_files(target_dir):
        target_groups[extract_image_key(path)].append(path)

    shared_keys = sorted(set(input_groups) & set(target_groups))
    if not shared_keys:
        raise RuntimeError("No restoration pairs were found. Check the input and target directories.")

    pairs: List[Tuple[Path, Path]] = []
    dropped = 0
    for key in shared_keys:
        noisy_images = sorted(input_groups[key])
        clean_images = sorted(target_groups[key])
        pair_count = min(len(noisy_images), len(clean_images))
        dropped += abs(len(noisy_images) - len(clean_images))
        for noisy_path, clean_path in zip(noisy_images[:pair_count], clean_images[:pair_count]):
            pairs.append((noisy_path, clean_path))

    if dropped:
        print(f"Warning: dropped {dropped} unmatched restoration files due to group size mismatch.")

    return pairs


class RestorationDataset(Dataset):
    def __init__(self, pairs: Sequence[Tuple[Path, Path]], image_size: int = 256) -> None:
        self.pairs = list(pairs)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        noisy_path, clean_path = self.pairs[index]
        noisy_image = Image.open(noisy_path).convert("RGB")
        clean_image = Image.open(clean_path).convert("RGB")
        return self.transform(noisy_image), self.transform(clean_image)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetRestoration(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 3, features: Sequence[int] = (64, 128, 256, 512)) -> None:
        super().__init__()
        self.down_blocks = nn.ModuleList()
        self.up_transpose = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        current_channels = in_channels
        for feature in features:
            self.down_blocks.append(DoubleConv(current_channels, feature))
            current_channels = feature

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        reversed_features = list(reversed(features))
        current_channels = features[-1] * 2
        for feature in reversed_features:
            self.up_transpose.append(nn.ConvTranspose2d(current_channels, feature, kernel_size=2, stride=2))
            self.up_blocks.append(DoubleConv(feature * 2, feature))
            current_channels = feature

        self.output_layer = nn.Sequential(
            nn.Conv2d(features[0], out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Standard U-Net forward path with skip connections for detail recovery.
        skip_connections: List[torch.Tensor] = []

        for down_block in self.down_blocks:
            x = down_block(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(len(self.up_transpose)):
            x = self.up_transpose[idx](x)
            skip = skip_connections[idx]
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = self.up_blocks[idx](x)

        return self.output_layer(x)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(model: nn.Module, save_path: Path, image_size: int) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "image_size": image_size,
            "architecture": "unet",
        },
        save_path,
    )


def load_restoration_model(checkpoint_path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, int]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    image_size = int(checkpoint.get("image_size", 256))
    model = UNetRestoration()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, {"image_size": image_size}


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, amp_enabled: bool) -> float:
    model.eval()
    total_loss = 0.0
    total_items = 0
    with torch.no_grad():
        for noisy_images, clean_images in loader:
            noisy_images = noisy_images.to(device, non_blocking=True)
            clean_images = clean_images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                outputs = model(noisy_images)
                loss = criterion(outputs, clean_images)
            batch_size = noisy_images.size(0)
            total_loss += loss.item() * batch_size
            total_items += batch_size
    return total_loss / max(total_items, 1)


def train_restoration_model(
    input_dir: Path,
    target_dir: Path,
    save_path: Path,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-4,
    image_size: int = 256,
    val_split: float = 0.1,
    early_stopping_patience: int = 6,
    num_workers: int = 0,
    seed: int = 42,
) -> None:
    # The restoration model is trained independently and saved for later inference use.
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    pairs = build_restoration_pairs(input_dir, target_dir)
    dataset = RestorationDataset(pairs, image_size=image_size)

    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    loader_kwargs = {"num_workers": num_workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **loader_kwargs)

    model = UNetRestoration().to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler(enabled=amp_enabled)

    best_val_loss = float("inf")
    patience_counter = 0

    print(f"Training restoration model on {device} with {len(train_dataset)} train pairs and {len(val_dataset)} val pairs.")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_items = 0

        for noisy_images, clean_images in train_loader:
            noisy_images = noisy_images.to(device, non_blocking=True)
            clean_images = clean_images.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                outputs = model(noisy_images)
                loss = criterion(outputs, clean_images)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size_actual = noisy_images.size(0)
            running_loss += loss.item() * batch_size_actual
            total_items += batch_size_actual

        train_loss = running_loss / max(total_items, 1)
        val_loss = evaluate(model, val_loader, criterion, device, amp_enabled)

        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, save_path, image_size=image_size)
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print("Early stopping triggered for restoration model.")
                break

    print(f"Best restoration validation loss: {best_val_loss:.4f}")
    print(f"Saved checkpoint to: {save_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    project_root = find_project_root()
    parser = argparse.ArgumentParser(description="Train a U-Net restoration model for grilled meat images.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=resolve_existing_dir(
            project_root,
            [
                "dataset/niku_edr/niku_in",
                "dataset/niku_edr/niku_edr/niku_in",
                "niku_edr/niku_in",
                "niku_edr/niku_edr/niku_in",
            ],
        ),
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=resolve_existing_dir(
            project_root,
            [
                "dataset/niku_edr/niku_out",
                "dataset/niku_edr/niku_edr/niku_out",
                "niku_edr/niku_out",
                "niku_edr/niku_edr/niku_out",
            ],
        ),
    )
    parser.add_argument("--save-path", type=Path, default=project_root / "models" / "restoration_model.pth")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train_restoration_model(
        input_dir=args.input_dir,
        target_dir=args.target_dir,
        save_path=args.save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        val_split=args.val_split,
        early_stopping_patience=args.early_stopping_patience,
        num_workers=args.num_workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
