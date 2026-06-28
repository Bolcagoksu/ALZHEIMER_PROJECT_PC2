import os
import shutil
import pandas as pd
import re

# =========================
# PC2 PATHS
# =========================

image_folder = "C:/stack_dataset"

csv_path = "C:/ADNI1_Complete_3Yr_1.5T_5_09_2026.csv"

output_folder = "C:/stack_3class_dataset"

# =========================
# OUTPUT
# =========================

os.makedirs(output_folder, exist_ok=True)

groups = ["AD", "CN", "MCI"]

for g in groups:

    os.makedirs(
        os.path.join(output_folder, g),
        exist_ok=True
    )

# =========================
# CSV
# =========================

df = pd.read_csv(csv_path)

label_dict = {}

for _, row in df.iterrows():

    subject = str(row["Subject"]).strip()

    group = str(row["Group"]).strip()

    label_dict[subject] = group

# =========================
# COPY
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

print("\n🔥 TOPLAM:", count)

print("🔥 PC2 STACK 3CLASS DATASET HAZIR")