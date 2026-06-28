import os
import shutil
import pandas as pd
import re

# =========================
# PC2 PATHS
# =========================

image_folder = "C:/roi_dataset"

csv_path = "C:/ADNI1_Complete_3Yr_1.5T_5_09_2026.csv"

output_folder = "C:/roi_labeled_dataset"

# =========================
# OUTPUT
# =========================

os.makedirs(output_folder, exist_ok=True)

# =========================
# LABEL KLASÖRLERİ
# =========================

groups = ["AD", "CN"]

for g in groups:

    os.makedirs(
        os.path.join(output_folder, g),
        exist_ok=True
    )

# =========================
# CSV OKU
# =========================

df = pd.read_csv(csv_path)

# =========================
# LABEL MAP
# =========================

label_dict = {}

for _, row in df.iterrows():

    subject = str(row["Subject"]).strip()

    group = str(row["Group"]).strip()

    label_dict[subject] = group

# =========================
# PNG DOSYALARI
# =========================

count = 0

for file in os.listdir(image_folder):

    if file.endswith(".png"):

        match = re.search(r"(\d+_S_\d+)", file)

        if match:

            subject_id = match.group(1)

            if subject_id in label_dict:

                group = label_dict[subject_id]

                if group in groups:

                    src = os.path.join(image_folder, file)

                    dst = os.path.join(
                        output_folder,
                        group,
                        file
                    )

                    shutil.copy(src, dst)

                    count += 1

                    print(file, "→", group)

print("\n🔥 TOPLAM KOPYALANAN:", count)

print("🔥 PC2 ROI LABEL DATASET HAZIR")