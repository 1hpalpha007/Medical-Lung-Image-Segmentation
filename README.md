# Medical Lung Mask Image Segmentation

UNet++ based lung segmentation trained on Shenzhen Hospital Chest X-ray dataset.

## Dataset
- 566 matched image-mask pairs (Shenzhen Hospital Chest X-rays)
- Binary lung masks — 24.3% average coverage per image

## Project Structure
- `dataset.py` — PyTorch Dataset class with augmentation pipeline (CLAHE, ElasticTransform, Flips)
- `model.py` — UNet++ architecture *(Week 2)*
- `train.py` — Training loop with Dice + BCE loss *(Week 2)*
- `inference.py` — FastAPI deployment *(Week 5)*

## Results
*In progress — target: ≥0.87 Dice score*


UNet-based lung segmentation on Shenzhen Hospital Chest X-ray dataset.

## Results
| Model | Test Dice | Val Dice |
|-------|-----------|----------|
| UNet (baseline) | 0.9512 | 0.9625 |
| UNet++ (in progress) | - | - |

## Sample Predictions
![Predictions](predictions.png)

## Dataset
- 566 matched image-mask pairs (Shenzhen Hospital Chest X-rays)
- Train/Val/Test split: 396 / 85 / 85

## Architecture
- UNet built from scratch in PyTorch (31M parameters)
- Custom Dice + BCE combined loss function
- Augmentation: HorizontalFlip, ElasticTransform, CLAHE, RandomBrightnessContrast

## Setup
```bash
pip install torch albumentations opencv-python scikit-learn
```

## Results
- Test Dice: **0.9512**
- Val Dice: **0.9625**
- Trained for 25 epochs on T4 GPU
