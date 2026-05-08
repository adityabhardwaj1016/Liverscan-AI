import nibabel as nib
import numpy as np
import cv2
import os

# INPUT FOLDERS
ct_folder = "dataset_seg/train_CT"
mask_folder = "dataset_seg/train_mask"

# OUTPUT FOLDERS
os.makedirs("dataset_seg/images", exist_ok=True)
os.makedirs("dataset_seg/masks", exist_ok=True)

count = 0

for file in os.listdir(ct_folder):

    if file.endswith(".nii"):

        ct_path = os.path.join(ct_folder, file)
        mask_path = os.path.join(mask_folder, file)

        ct = nib.load(ct_path).get_fdata()
        mask = nib.load(mask_path).get_fdata()

        # Loop through slices
        for i in range(ct.shape[2]):

            img = ct[:, :, i]
            m = mask[:, :, i]

            # Normalize image
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
            img = img.astype(np.uint8)

            # Mask → binary
            m = (m > 0).astype(np.uint8) * 255

            cv2.imwrite(f"dataset_seg/images/{count}.png", img)
            cv2.imwrite(f"dataset_seg/masks/{count}.png", m)

            count += 1

print("✅ Conversion Done:", count, "images created")