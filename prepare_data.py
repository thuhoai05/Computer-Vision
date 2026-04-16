import os
import cv2
import numpy as np

image_dir = "dataset/images/train"
mask_dir = "dataset/masks/train"

os.makedirs(mask_dir, exist_ok=True)

print("Total images:", len(os.listdir(image_dir)))

for img_name in os.listdir(image_dir):
    print("Processing:", img_name)

    img_path = os.path.join(image_dir, img_name)
    name = os.path.splitext(img_name)[0]
    mask_path = os.path.join(mask_dir, name + ".png")

    img = cv2.imread(img_path)
    
    if img is None:
        print("ERROR reading:", img_name)
        continue

    h, w = img.shape[:2]

    if "Tp" in img_name:
        mask = np.ones((h, w), dtype=np.uint8) * 255
    else:
        mask = np.zeros((h, w), dtype=np.uint8)

    cv2.imwrite(mask_path, mask)

print("DONE MASK!")