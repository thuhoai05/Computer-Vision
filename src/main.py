# test DataLoader
import torch
from torch.utils.data import DataLoader
from src.dataset import CASIADataset   # ⚠️ sửa chỗ này nếu file nằm trong src

# đường dẫn
image_dir = "dataset/images/train"
mask_dir = "dataset/masks/train"

# dataset (bật augmentation)
dataset = CASIADataset(image_dir, mask_dir, train=True)

# dataloader
dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=2,   # tăng tốc load data
    pin_memory=True  # tốt nếu dùng GPU sau này
)

# test
for img, mask in dataloader:
    print("Image shape:", img.shape)
    print("Mask shape:", mask.shape)
    break