from inspect import signature
from pathlib import Path
from typing import Tuple

import cv2
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, Subset


def get_transforms(img_size: tuple[int, int] = (256, 256)):
    shift_scale_rotate_args = {
        "shift_limit": 0.0625,
        "scale_limit": 0.1,
        "rotate_limit": 15,
        "p": 0.5,
        "border_mode": cv2.BORDER_CONSTANT,
    }
    if "fill" in signature(A.ShiftScaleRotate).parameters:
        shift_scale_rotate_args["fill"] = 0
    else:
        shift_scale_rotate_args["value"] = 0

    if "std_range" in signature(A.GaussNoise).parameters:
        gauss_noise = A.GaussNoise(std_range=(0.0124, 0.0277), p=0.2)
    else:
        gauss_noise = A.GaussNoise(var_limit=(10.0, 50.0), p=0.2)

    train_transform = A.Compose(
        [
            A.Resize(height=img_size[0], width=img_size[1]),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(**shift_scale_rotate_args),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
            gauss_noise,
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ]
    )

    val_transform = A.Compose(
        [
            A.Resize(height=img_size[0], width=img_size[1]),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ]
    )

    return train_transform, val_transform


def find_matching_pairs(image_dir: Path, mask_dir: Path):
    image_files = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )
    mask_files = sorted(
        p for p in mask_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )

    image_map = {p.stem: p for p in image_files}
    pairs = []

    def normalize_name(name: str) -> str:
        for prefix in ("image_", "img_", "frame_", "scene_", "sample_", ""):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        for suffix in ("_mask", "_gt", "_seg", "_label", "_annotation", "_labels", "_binary"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        return name

    normalized_image_map = {normalize_name(p.stem): p for p in image_files}

    for mask_path in mask_files:
        stem = mask_path.stem
        candidates = [stem, normalize_name(stem)]

        for cand in candidates:
            if cand in image_map:
                pairs.append((image_map[cand], mask_path))
                break
            if cand in normalized_image_map:
                pairs.append((normalized_image_map[cand], mask_path))
                break

    if not pairs:
        raise ValueError(
            f"No matching image-mask pairs found in {image_dir} and {mask_dir}.\n"
            "Common naming patterns supported: image_001.png + mask_001.png, "
            "img_001.png + img_001_mask.png, frame_0001.png + frame_0001_label.png"
        )

    return pairs


def resolve_dataset_paths(root_dir: str) -> Tuple[str, str, str, str]:
    root = Path(root_dir)

    candidates = [
        (root / "images" / "train", root / "masks" / "train", root / "images" / "val", root / "masks" / "val"),
        (root / "train" / "images", root / "train" / "masks", root / "val" / "images", root / "val" / "masks"),
        (root / "train_images", root / "train_masks", root / "val_images", root / "val_masks"),
        (root / "images", root / "masks", root / "images", root / "masks"),
    ]

    for tr_img, tr_mask, val_img, val_mask in candidates:
        if tr_img.exists() and tr_mask.exists() and val_img.exists() and val_mask.exists():
            return str(tr_img), str(tr_mask), str(val_img), str(val_mask)

    raise FileNotFoundError(
        f"Could not find dataset folders under {root}. "
        "Expected a structure like:\n"
        "  root/images/train  +  root/masks/train\n"
        "  root/images/val    +  root/masks/val"
    )


class SegmentationDataset(Dataset):
    def __init__(self, image_dir: str, mask_dir: str, transform=None):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform
        self.pairs = find_matching_pairs(self.image_dir, self.mask_dir)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        mask = (mask > 127).unsqueeze(0).to(torch.float32)
        return image, mask


def get_dataloaders(
    train_img_dir: str,
    train_mask_dir: str,
    val_img_dir: str,
    val_mask_dir: str,
    batch_size: int = 8,
    img_size: tuple[int, int] = (256, 256),
    num_workers: int = 4,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
):
    train_transform, val_transform = get_transforms(img_size)

    train_ds = SegmentationDataset(train_img_dir, train_mask_dir, transform=train_transform)
    val_ds = SegmentationDataset(val_img_dir, val_mask_dir, transform=val_transform)

    if max_train_samples is not None:
        if max_train_samples < 1:
            raise ValueError("max_train_samples must be positive")
        train_ds = Subset(train_ds, range(min(max_train_samples, len(train_ds))))

    if max_val_samples is not None:
        if max_val_samples < 1:
            raise ValueError("max_val_samples must be positive")
        val_ds = Subset(val_ds, range(min(max_val_samples, len(val_ds))))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader
