import os
import cv2

# =========================
# PC2 PATHS
# =========================

input_folder = "C:/final_dataset"

output_folder = "C:/roi_dataset"

os.makedirs(output_folder, exist_ok=True)

# =========================
# ROI KOORDİNATLARI
# =========================

# sagittal hippocampus region

x1 = 35
x2 = 95

y1 = 45
y2 = 105

# =========================
# PROCESS
# =========================

for file in os.listdir(input_folder):

    if file.endswith(".png"):

        path = os.path.join(input_folder, file)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        # ROI crop
        roi = img[y1:y2, x1:x2]

        # resize
        roi = cv2.resize(roi, (128, 128))

        out_path = os.path.join(output_folder, file)

        cv2.imwrite(out_path, roi)

        print(file, "ROI OK")

print("🔥 PC2 ROI DATASET HAZIR")