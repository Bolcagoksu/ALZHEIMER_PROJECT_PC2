import os
import nibabel as nib
import numpy as np
import cv2

# =========================
# PC2 PATHS
# =========================

input_folder = "C:/registered"

output_folder = "C:/coronal_dataset"

os.makedirs(output_folder, exist_ok=True)

# =========================
# ENTROPY
# =========================

def entropy(img):

    hist = cv2.calcHist(
        [img],
        [0],
        None,
        [256],
        [0,256]
    )

    hist = hist / hist.sum()

    hist = hist.flatten()

    hist = hist[hist > 0]

    return -np.sum(hist * np.log2(hist))

# =========================
# PROCESS
# =========================

for file in os.listdir(input_folder):

    if file.endswith(".nii"):

        path = os.path.join(input_folder, file)

        img = nib.load(path)

        data = img.get_fdata()

        # normalize
        data = (data - np.min(data)) / (
            np.max(data) - np.min(data) + 1e-8
        )

        data = (data * 255).astype(np.uint8)

        # =====================
        # AXIAL ENTROPY
        # =====================

        best_entropy = -1

        best_z = 0

        for z in range(data.shape[2]):

            axial = data[:, :, z]

            e = entropy(axial)

            if e > best_entropy:

                best_entropy = e

                best_z = z

        # =====================
        # CORONAL INDEX
        # =====================

        mid_y = data.shape[1] // 2

        # 6 neighboring slices
        for y in range(mid_y-3, mid_y+3):

            coronal = data[:, y, :]

            coronal = cv2.rotate(
                coronal,
                cv2.ROTATE_90_CLOCKWISE
            )

            # =================
            # ROI
            # =================

            roi = coronal[40:120, 30:110]

            roi = cv2.resize(roi, (128,128))

            filename = f"{file}_coronal_{y}.png"

            cv2.imwrite(
                os.path.join(output_folder, filename),
                roi
            )

            print(filename)

print("🔥 PC2 CORONAL DATASET HAZIR")