import os
import shutil
import random
import re

# =========================
# PC2 PATHS
# =========================

input_folder = "C:/labeled_dataset"

output_folder = "C:/dataset_split"

# =========================
# SPLIT ORANLARI
# =========================

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# =========================
# RANDOM SEED
# =========================

random.seed(42)

# =========================
# SINIFLAR
# =========================

classes = ["AD", "CN", "MCI"]

# =========================
# OUTPUT KLASÖRLERİ
# =========================

for split in ["train", "val", "test"]:

    for cls in classes:

        os.makedirs(
            os.path.join(output_folder, split, cls),
            exist_ok=True
        )

# =========================
# HER SINIF İÇİN
# =========================

for cls in classes:

    class_folder = os.path.join(input_folder, cls)

    files = os.listdir(class_folder)

    # =====================
    # HASTA ID TOPLA
    # =====================

    patient_dict = {}

    for file in files:

        match = re.search(r"(\d+_S_\d+)", file)

        if match:

            patient_id = match.group(1)

            if patient_id not in patient_dict:

                patient_dict[patient_id] = []

            patient_dict[patient_id].append(file)

    # =====================
    # HASTALARI KARIŞTIR
    # =====================

    patients = list(patient_dict.keys())

    random.shuffle(patients)

    # =====================
    # SPLIT
    # =====================

    total = len(patients)

    train_end = int(total * train_ratio)

    val_end = int(total * (train_ratio + val_ratio))

    train_patients = patients[:train_end]

    val_patients = patients[train_end:val_end]

    test_patients = patients[val_end:]

    split_map = {
        "train": train_patients,
        "val": val_patients,
        "test": test_patients
    }

    # =====================
    # DOSYALARI KOPYALA
    # =====================

    for split_name, patient_list in split_map.items():

        for patient_id in patient_list:

            for file in patient_dict[patient_id]:

                src = os.path.join(class_folder, file)

                dst = os.path.join(
                    output_folder,
                    split_name,
                    cls,
                    file
                )

                shutil.copy(src, dst)

                print(file, "→", split_name, cls)

print("🔥 PC2 PATIENT SPLIT TAMAMLANDI")