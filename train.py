from pathlib import Path

import torch
from tqdm import tqdm

from dataset_loader import get_dataloaders, resolve_dataset_paths
from unet_model import DiceBCELoss, LargeUNet


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    loop = tqdm(loader, desc="Training", leave=False)

    for images, masks in loop:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        loop.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    total_dice = 0.0

    for images, masks in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, masks)

        running_loss += loss.item()

        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        intersection = (preds * masks).sum()
        dice = (2.0 * intersection + 1e-5) / (preds.sum() + masks.sum() + 1e-5)
        total_dice += dice.item()

    return running_loss / len(loader), total_dice / len(loader)


def train_model(
    dataset_root: str = ".",
    batch_size: int = 8,
    img_size=(256, 256),
    epochs: int = 10,
    features: list[int] | None = None,
    num_workers: int = 4,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
):
    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    train_img_dir, train_mask_dir, val_img_dir, val_mask_dir = resolve_dataset_paths(str(dataset_root))
    train_loader, val_loader = get_dataloaders(
        train_img_dir=train_img_dir,
        train_mask_dir=train_mask_dir,
        val_img_dir=val_img_dir,
        val_mask_dir=val_mask_dir,
        batch_size=batch_size,
        img_size=img_size,
        num_workers=num_workers,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_features = features or [64, 128, 256, 512, 1024]
    model = LargeUNet(in_channels=3, out_channels=1, features=model_features).to(device)
    criterion = DiceBCELoss(weight_bce=0.5, weight_dice=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_dice = -1.0
    checkpoint_path = "best_oilspill_unet.pth"

    print("\nStarting training...\n")
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_dice = validate(model, val_loader, criterion, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_dice": val_dice,
                    "model_features": model_features,
                },
                checkpoint_path,
            )
            print(f"Saved best checkpoint: {checkpoint_path} (Dice={val_dice:.4f})")

    print("\nTraining complete!")
    return checkpoint_path


if __name__ == "__main__":
    train_model()
