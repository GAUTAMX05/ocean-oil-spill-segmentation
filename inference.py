from pathlib import Path

import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

from unet_model import LargeUNet


def predict_mask(model: torch.nn.Module, image: np.ndarray, device: torch.device, img_size: tuple[int, int] = (256, 256)) -> np.ndarray:
    model.eval()

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = A.Compose(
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

    tensor = transform(image=rgb)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits)
        pred = (probs > 0.5).squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)

    return pred * 255


def run_inference(model_path: str, image_path: str, output_path: str, img_size: tuple[int, int] = (256, 256)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    model = LargeUNet(
        in_channels=3,
        out_channels=1,
        features=checkpoint.get("model_features", [64, 128, 256, 512, 1024]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    pred_mask = predict_mask(model, image, device, img_size=img_size)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), pred_mask)
    print(f"Saved predicted mask to: {out_file}")


def batch_infer_folder(model_path: str, input_dir: str, output_dir: str, img_size: tuple[int, int] = (256, 256)):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_paths = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts]
    if not image_paths:
        raise FileNotFoundError(f"No images found in folder: {input_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    model = LargeUNet(
        in_channels=3,
        out_channels=1,
        features=checkpoint.get("model_features", [64, 128, 256, 512, 1024]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    for img_path in sorted(image_paths):
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Skipping unreadable image: {img_path}")
            continue

        pred_mask = predict_mask(model, image, device, img_size=img_size)
        out_path = output_dir / f"{img_path.stem}_mask.png"
        cv2.imwrite(str(out_path), pred_mask)
        print(f"Saved {out_path}")

    print(f"Batch inference complete. Output folder: {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inference for oil-spill segmentation")
    parser.add_argument("--model_path", type=str, default="best_oilspill_unet.pth")
    parser.add_argument("--image_path", type=str, default="test_image.png")
    parser.add_argument("--output_path", type=str, default="predicted_mask.png")
    parser.add_argument("--input_dir", type=str, default="images")
    parser.add_argument("--output_dir", type=str, default="predicted_masks")
    parser.add_argument("--batch", action="store_true")
    args = parser.parse_args()

    if args.batch:
        batch_infer_folder(args.model_path, args.input_dir, args.output_dir)
    else:
        run_inference(args.model_path, args.image_path, args.output_path)
