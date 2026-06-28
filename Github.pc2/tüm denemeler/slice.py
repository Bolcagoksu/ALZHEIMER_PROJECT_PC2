import os
import nibabel as nib
import numpy as np
import cv2

input_folder = "C:/registered"
output_folder = "C:/slices"

os.makedirs(output_folder, exist_ok=True)

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if ".nii" in file:   # daha esnek kontrol

            input_path = os.path.join(root, file)

            print("Processing:", input_path)

            img = nib.load(input_path)
            data = img.get_fdata()

            mid = data.shape[1] // 2

            for i in range(mid-3, mid+3):
                slice_img = data[:, i, :]

                slice_img = (slice_img - np.min(slice_img)) / (np.max(slice_img) - np.min(slice_img) + 1e-8)
                slice_img = (slice_img * 255).astype(np.uint8)

                filename = f"{file}_slice_{i}.png"
                cv2.imwrite(os.path.join(output_folder, filename), slice_img)

print("GERÇEKTEN bitti 🚀")