import os
import nibabel as nib
import numpy as np
import cv2

input_folder = "C:/registered"
output_folder = "C:/slices_new"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if ".nii" in file:

        input_path = os.path.join(input_folder, file)
        print("Processing:", input_path)

        img = nib.load(input_path)
        data = img.get_fdata()

        mid = data.shape[0] // 2  # sagittal

        for i in range(mid-2, mid+3):
            slice_img = data[i, :, :]

            slice_img = (slice_img - np.min(slice_img)) / (np.max(slice_img) - np.min(slice_img) + 1e-8)
            slice_img = (slice_img * 255).astype(np.uint8)

            filename = f"{file}_slice_{i}.png"
            cv2.imwrite(os.path.join(output_folder, filename), slice_img)

print("PC2 sagittal slice bitti 🚀")