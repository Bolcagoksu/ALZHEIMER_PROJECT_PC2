import os
import cv2
import numpy as np
import re
from collections import defaultdict

# ==================================
# PATHS
# ==================================

input_folder = r"C:\roi_dataset"

output_folder = r"C:\stack5_dataset"

os.makedirs(output_folder, exist_ok=True)

# ==================================
# GROUP FILES
# ==================================

patient_dict = defaultdict(list)

for file in os.listdir(input_folder):

    if not file.endswith(".png"):
        continue

    match = re.search(
        r"(.*)_x(\d+)\.png",
        file
    )

    if match:

        prefix = match.group(1)

        xnum = int(match.group(2))

        patient_dict[prefix].append(
            (xnum, file)
        )

# ==================================
# CREATE 5-SLICE STACKS
# ==================================

count = 0

for prefix in patient_dict:

    slices = sorted(patient_dict[prefix])

    if len(slices) < 5:
        continue

    for i in range(
        2,
        len(slices) - 2
    ):

        imgs = []

        for j in range(
            i - 2,
            i + 3
        ):

            img = cv2.imread(
                os.path.join(
                    input_folder,
                    slices[j][1]
                ),
                cv2.IMREAD_GRAYSCALE
            )

            if img is None:
                break

            imgs.append(img)

        if len(imgs) != 5:
            continue

        volume = np.stack(
            imgs,
            axis=0
        )

        filename = (
            prefix
            + f"_center{i}.npy"
        )

        np.save(
            os.path.join(
                output_folder,
                filename
            ),
            volume
        )

        count += 1

print("\nTOPLAM DOSYA:", count)

print("🔥 PC2 STACK5 DATASET HAZIR")