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
