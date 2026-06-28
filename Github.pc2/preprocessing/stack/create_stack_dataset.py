import os
import cv2
import numpy as np
import re
from collections import defaultdict

# =========================
# PC2 PATHS
# =========================

input_folder = "C:/roi_dataset"

output_folder = "C:/stack_dataset"

os.makedirs(output_folder, exist_ok=True)

# =========================
# GROUP FILES
# =========================

patient_dict = defaultdict(list)

for file in os.listdir(input_folder):

    if file.endswith(".png"):

        match = re.search(
            r"(.*)_x(\d+)\.png",
            file
        )

        if match:

            prefix = match.group(1)

            xnum = int(match.group(2))

            patient_dict[prefix].append((xnum, file))

# =========================
# CREATE STACKS
# =========================

for prefix in patient_dict:

    slices = sorted(patient_dict[prefix])

    if len(slices) < 6:
        continue

    # STACK 1

    img1 = cv2.imread(
        os.path.join(input_folder, slices[0][1]),
        cv2.IMREAD_GRAYSCALE
    )

    img2 = cv2.imread(
        os.path.join(input_folder, slices[2][1]),
        cv2.IMREAD_GRAYSCALE
    )

    img3 = cv2.imread(
        os.path.join(input_folder, slices[4][1]),
        cv2.IMREAD_GRAYSCALE
    )

    stack1 = np.stack([img1, img2, img3], axis=-1)

    filename1 = prefix + "_stack1.png"

    cv2.imwrite(
        os.path.join(output_folder, filename1),
        stack1
    )

    # STACK 2

    img4 = cv2.imread(
        os.path.join(input_folder, slices[1][1]),
        cv2.IMREAD_GRAYSCALE
    )

    img5 = cv2.imread(
        os.path.join(input_folder, slices[3][1]),
        cv2.IMREAD_GRAYSCALE
    )

    img6 = cv2.imread(
        os.path.join(input_folder, slices[5][1]),
        cv2.IMREAD_GRAYSCALE
    )

    stack2 = np.stack([img4, img5, img6], axis=-1)

    filename2 = prefix + "_stack2.png"

    cv2.imwrite(
        os.path.join(output_folder, filename2),
        stack2
    )

    print(prefix, "STACK OK")

print("🔥 PC2 STACK DATASET HAZIR")