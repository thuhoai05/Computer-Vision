# bộ não đọc dữ liệu
import os
import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class CASIADataset(Dataset):
    def __init__(self, image_dir, mask_dir, train=True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = os.listdir(image_dir)

        # 🎯 Transform cho IMAGE
        if train:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),

                transforms.Resize((256, 256)),

                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),

                transforms.ToTensor(),

                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])
        else:
            # test thì KHÔNG augmentation
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])

        # 🎯 Transform cho MASK (KHÔNG normalize)
        self.mask_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.image_dir, img_name)
        name = os.path.splitext(img_name)[0]
        mask_path = os.path.join(self.mask_dir, name + ".png")

        # đọc ảnh
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, 0)  # grayscale

        # 🎯 apply transform
        image = self.transform(image)
        mask = self.mask_transform(mask)

        return image, mask