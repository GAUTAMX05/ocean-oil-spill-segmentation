import argparse

from evaluate import evaluate_model_summary
from inference import batch_infer_folder, run_inference
from train import train_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Oil spill segmentation workflow launcher")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--infer", action="store_true", help="Run single-image inference")
    parser.add_argument("--batch_infer", action="store_true", help="Run batch inference on a folder")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model on validation data")

    parser.add_argument("--dataset_root", type=str, default=".", help="Dataset root path")
    parser.add_argument("--model_path", type=str, default="best_oilspill_unet.pth", help="Checkpoint path")
    parser.add_argument("--image_path", type=str, default="test_image.png", help="Single image input")
    parser.add_argument("--output_path", type=str, default="predicted_mask.png", help="Mask output path")
    parser.add_argument("--input_dir", type=str, default="images", help="Folder with input images for batch inference")
    parser.add_argument("--output_dir", type=str, default="predicted_masks", help="Folder for batch inference outputs")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_size", type=int, nargs=2, default=(256, 256), metavar=("H", "W"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--features",
        type=int,
        nargs="+",
        default=None,
        help="Encoder widths, e.g. --features 16 32 64 128",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)

    args = parser.parse_args()

    if args.train:
        train_model(
            dataset_root=args.dataset_root,
            batch_size=args.batch_size,
            img_size=tuple(args.img_size),
            epochs=args.epochs,
            features=args.features,
            num_workers=args.num_workers,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
        )
    elif args.infer:
        run_inference(args.model_path, args.image_path, args.output_path, img_size=tuple(args.img_size))
    elif args.batch_infer:
        batch_infer_folder(args.model_path, args.input_dir, args.output_dir, img_size=tuple(args.img_size))
    elif args.evaluate:
        evaluate_model_summary(args.model_path, args.dataset_root, img_size=tuple(args.img_size), batch_size=args.batch_size)
    else:
        print("No option selected. Choose one of: --train, --infer, --batch_infer, --evaluate")
