import os
import shutil
import pandas as pd
import re

# =========================
# PC2 PATHS
# =========================

image_folder = r"C:\roi_dataset"

csv_path = r"C:\ADNI1_Complete_3Yr_1.5T_5_09_2026.csv"

output_folder = r"C:\roi_3class_dataset"

# =========================
# CREATE OUTPUT
# =========================

os.makedirs(output_folder, exist_ok=True)

for cls in ["AD", "CN", "MCI"]:
    os.makedirs(
        os.path.join(output_folder, cls),
        exist_ok=True
    )

# =========================
# READ CSV
# =========================

df = pd.read_csv(csv_path)

label_dict = {}

for _, row in df.iterrows():

    subject = str(row["Subject"]).strip()

    group = str(row["Group"]).strip()

    label_dict[subject] = group

# =========================
# COPY FILES
# =========================

copied = 0

for file in os.listdir(image_folder):

    if not file.endswith(".png"):
        continue

    match = re.search(r"(\d+_S_\d+)", file)

    if not match:
        continue

    subject_id = match.group(1)

    if subject_id not in label_dict:
        continue

    label = label_dict[subject_id]

    if label not in ["AD", "CN", "MCI"]:
        continue

    src = os.path.join(image_folder, file)

    dst = os.path.join(
        output_folder,
        label,
        file
    )

    shutil.copy(src, dst)

    copied += 1

print("\n===================")
print("TOPLAM DOSYA:", copied)
print("ROI 3CLASS DATASET HAZIR")