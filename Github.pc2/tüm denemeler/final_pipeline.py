import os
import nibabel as nib
import numpy as np
import cv2

# =========================
# PC2 PATHS
# =========================

input_folder = "C:/registered"
output_folder = "C:/final_dataset"

os.makedirs(output_folder, exist_ok=True)

# =========================
# ENTROPY
# =========================

def entropy(img):

    hist = np.histogram(img.flatten(), bins=256)[0]

    hist = hist / np.sum(hist)

    hist = hist[hist > 0]

    return -np.sum(hist * np.log2(hist))

# =========================
# MAIN LOOP
# =========================

for file in os.listdir(input_folder):

    if ".nii" in file:

        path = os.path.join(input_folder, file)

        print("Processing:", path)

        img = nib.load(path)

        data = img.get_fdata()

        best_entropy = -1
        best_z = 0

        # ==========================================
        # 1️⃣ AXIAL ENTROPY (ÜSTTEN)
        # ==========================================

        z_mid = data.shape[2] // 2

        for z in range(z_mid - 15, z_mid + 15):

            axial = data[:, :, z]

            axial = (
                (axial - np.min(axial))
                /
                (np.max(axial) - np.min(axial) + 1e-8)
            )

            axial = (axial * 255).astype(np.uint8)

            # ==========================
            # FILTERS
            # ==========================

            if np.mean(axial) < 25:
                continue

            if np.std(axial) < 20:
                continue

            edges = cv2.Canny(axial, 50, 150)

            if np.sum(edges) < 500:
                continue

            e = entropy(axial)

            if e > best_entropy:

                best_entropy = e

                best_z = z

        # ==========================================
        # 2️⃣ SAGITTAL SLICES (YANDAN)
        # ==========================================

        x_mid = data.shape[0] // 2

        for x in range(x_mid - 3, x_mid + 3):

            sagittal = data[x, :, :]

            sagittal = (
                (sagittal - np.min(sagittal))
                /
                (np.max(sagittal) - np.min(sagittal) + 1e-8)
            )

            sagittal = (sagittal * 255).astype(np.uint8)

            # ==========================
            # FILTERS
            # ==========================

            if np.mean(sagittal) < 25:
                continue

            if np.std(sagittal) < 20:
                continue

            edges = cv2.Canny(sagittal, 50, 150)

            if np.sum(edges) < 500:
                continue

            # ==========================
            # RESIZE
            # ==========================

            sagittal = cv2.resize(sagittal, (128, 128))

            filename = f"{file}_z{best_z}_x{x}.png"

            cv2.imwrite(
                os.path.join(output_folder, filename),
                sagittal
            )

print("🔥 PC2 FINAL DATASET HAZIR")