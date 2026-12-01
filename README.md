# Ocean Oil Spill Segmentation

A PyTorch U-Net implementation for detecting oil spills in satellite or aerial images and producing binary segmentation masks.

## Dataset

The project dataset is available from Zenodo:

https://zenodo.org/records/15298010

Download the dataset and extract it locally. The loader supports common split layouts such as:

```text
dataset/
├── images/
│   ├── train/
│   └── val/
└── masks/
    ├── train/
    └── val/
```

The repository does not contain the dataset.

## Model

The implementation uses a residual U-Net with configurable encoder widths, Dice + binary cross-entropy loss, and mixed-precision CUDA training when available.

A trained checkpoint is included as `best_oilspill_unet.pth`.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Usage

Train:

```powershell
python launcher.py --train --dataset_root "C:\path\to\dataset" --epochs 10
```

Evaluate:

```powershell
python launcher.py --evaluate --dataset_root "C:\path\to\dataset"
```

Run inference on one image:

```powershell
python launcher.py --infer --model_path best_oilspill_unet.pth --image_path "C:\path\to\image.png" --output_path predicted_mask.png
```

Run inference on a folder:

```powershell
python launcher.py --batch_infer --model_path best_oilspill_unet.pth --input_dir "C:\path\to\images" --output_dir predicted_masks
```
