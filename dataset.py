
import os, cv2, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split

img_dir  = '/content/data/images/images'
mask_dir = '/content/data/mask/mask'

class ChestXrayDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_ids, augment=False):
        self.img_dir   = img_dir
        self.mask_dir  = mask_dir
        self.img_ids   = img_ids
        self.transform = self._build_transforms(augment)

    def _build_transforms(self, augment):
        base = [
            A.Resize(256, 256),
            A.Normalize(mean=(0.485,), std=(0.229,)),
            ToTensorV2()
        ]
        if augment:
            aug = [
                A.HorizontalFlip(p=0.5),
                A.RandomRotate90(p=0.3),
                A.ElasticTransform(p=0.3),
                A.CLAHE(p=0.4),
                A.RandomBrightnessContrast(p=0.3),
            ]
            return A.Compose(aug + base)
        return A.Compose(base)

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img    = cv2.imread(f"{img_dir}/{img_id}.png", cv2.IMREAD_GRAYSCALE)
        mask   = cv2.imread(f"{mask_dir}/{img_id}_mask.png", cv2.IMREAD_GRAYSCALE)
        mask   = (mask > 127).astype(np.float32)
        transformed = self.transform(image=img, mask=mask)
        image  = transformed["image"].float()
        mask   = transformed["mask"].unsqueeze(0).float()
        return image, mask
