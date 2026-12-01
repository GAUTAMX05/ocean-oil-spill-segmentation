import os
import sys
from pathlib import Path

from evaluate import evaluate_model_summary
from inference import batch_infer_folder, run_inference
from train import train_model


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def show_menu():
    print("\n=== OIL SPILL SEGMENTATION WORKFLOW ===")
    print("1. Train model")
    print("2. Single-image inference")
    print("3. Batch inference")
    print("4. Evaluate model")
    print("5. Exit")


def get_dataset_root():
    default = "."
    value = input(f"Enter dataset root [{default}]: ").strip()
    return value if value else default


def main():
    while True:
        clear_screen()
        show_menu()
        choice = input("Choose an option (1-5): ").strip()

        if choice == "1":
            dataset_root = get_dataset_root()
            train_model(dataset_root=dataset_root)
        elif choice == "2":
            model_path = input("Model checkpoint path [best_oilspill_unet.pth]: ").strip() or "best_oilspill_unet.pth"
            image_path = input("Input image path: ").strip()
            output_path = input("Output mask path [predicted_mask.png]: ").strip() or "predicted_mask.png"
            run_inference(model_path, image_path, output_path)
        elif choice == "3":
            model_path = input("Model checkpoint path [best_oilspill_unet.pth]: ").strip() or "best_oilspill_unet.pth"
            input_dir = input("Input image folder [images]: ").strip() or "images"
            output_dir = input("Output mask folder [predicted_masks]: ").strip() or "predicted_masks"
            batch_infer_folder(model_path, input_dir, output_dir)
        elif choice == "4":
            model_path = input("Model checkpoint path [best_oilspill_unet.pth]: ").strip() or "best_oilspill_unet.pth"
            dataset_root = get_dataset_root()
            evaluate_model_summary(model_path, dataset_root)
        elif choice == "5":
            print("Exiting...")
            break
        else:
            print("Invalid option. Please try again.")

        input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()
