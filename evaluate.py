from pathlib import Path

import torch
from tqdm import tqdm

from dataset_loader import get_dataloaders, resolve_dataset_paths
from unet_model import DiceBCELoss, LargeUNet


def evaluate_model_summary(model_path: str, dataset_root: str, img_size: tuple[int, int] = (256, 256), batch_size: int = 8):
    dataset_root = Path(dataset_root)
    train_img_dir, train_mask_dir, val_img_dir, val_mask_dir = resolve_dataset_paths(str(dataset_root))
    _, val_loader = get_dataloaders(
        train_img_dir=train_img_dir,
        train_mask_dir=train_mask_dir,
        val_img_dir=val_img_dir,
        val_mask_dir=val_mask_dir,
        batch_size=batch_size,
        img_size=img_size,
        num_workers=4,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    model = LargeUNet(
        in_channels=3,
        out_channels=1,
        features=checkpoint.get("model_features", [64, 128, 256, 512, 1024]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    criterion = DiceBCELoss(weight_bce=0.5, weight_dice=0.5)
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_precision = 0.0
    total_recall = 0.0
    total_f1 = 0.0
    count = 0

    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc="Evaluating", leave=False):
            images = images.to(device)
            masks = masks.to(device)

            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, masks)

            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            intersection = (preds * masks).sum(dim=(1, 2, 3))
            union = (preds + masks).clamp(0, 1).sum(dim=(1, 2, 3))
            iou = (intersection + 1e-5) / (union + 1e-5)
            precision = (preds * masks).sum(dim=(1, 2, 3)) / (preds.sum(dim=(1, 2, 3)) + 1e-5)
            recall = (preds * masks).sum(dim=(1, 2, 3)) / (masks.sum(dim=(1, 2, 3)) + 1e-5)
            f1 = (2 * precision * recall) / (precision + recall + 1e-5)

            total_loss += loss.item()
            total_dice += ((2.0 * intersection + 1e-5) / (preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + 1e-5)).mean().item()
            total_iou += iou.mean().item()
            total_precision += precision.mean().item()
            total_recall += recall.mean().item()
            total_f1 += f1.mean().item()
            count += 1

    summary = {
        "val_loss": total_loss / max(count, 1),
        "dice": total_dice / max(count, 1),
        "iou": total_iou / max(count, 1),
        "precision": total_precision / max(count, 1),
        "recall": total_recall / max(count, 1),
        "f1_score": total_f1 / max(count, 1),
    }

    print("\nEvaluation Summary")
    print("-" * 40)
    for k, v in summary.items():
        print(f"{k:>12}: {v:.4f}")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluation for oil-spill segmentation model")
    parser.add_argument("--model_path", type=str, default="best_oilspill_unet.pth")
    parser.add_argument("--dataset_root", type=str, default=".")
    args = parser.parse_args()

    evaluate_model_summary(args.model_path, args.dataset_root)
