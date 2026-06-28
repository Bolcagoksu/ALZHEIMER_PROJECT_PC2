import os
import cv2

input_folder = r"C:\final_dataset"

output_folder = r"C:\roi_dataset_v2"

os.makedirs(output_folder, exist_ok=True)

# ROI V2

x1 = 20
x2 = 110

y1 = 25
y2 = 115

for file in os.listdir(input_folder):

    if file.endswith(".png"):

        path = os.path.join(input_folder, file)

        img = cv2.imread(
            path,
            cv2.IMREAD_GRAYSCALE
        )

        if img is None:
            continue

        roi = img[y1:y2, x1:x2]

        roi = cv2.resize(
            roi,
            (128,128)
        )

        cv2.imwrite(
            os.path.join(
                output_folder,
                file
            ),
            roi
        )

print("🔥 PC2 ROI V2 HAZIR")