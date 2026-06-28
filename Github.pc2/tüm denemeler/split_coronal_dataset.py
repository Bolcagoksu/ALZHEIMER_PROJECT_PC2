import os
import shutil
import random
import re

# =========================
# PC2 PATHS
# =========================

input_folder = "C:/coronal_labeled_dataset"

output_folder = "C:/coronal_split"

# =========================
# SPLIT
# =========================

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

random.seed(42)

classes = ["AD", "CN"]

# =========================
# OUTPUT
# =========================

for split in ["train", "val", "test"]:

    for cls in classes:

        os.makedirs(
            os.path.join(output_folder, split, cls),
            exist_ok=True
        )

# =========================
# PROCESS
# =========================

for cls in classes:

    class_folder = os.path.join(input_folder, cls)

    files = os.listdir(class_folder)

    patient_dict = {}

    # =====================
    # PATIENT GROUP
    # =====================

    for file in files:

        match = re.search(r"(\d+_S_\d+)", file)

        if match:

            patient_id = match.group(1)

            if patient_id not in patient_dict:

                patient_dict[patient_id] = []

            patient_dict[patient_id].append(file)

    # =====================
    # SHUFFLE
    # =====================

    patients = list(patient_dict.keys())

    random.shuffle(patients)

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
    # COPY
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

print("🔥 PC2 CORONAL SPLIT HAZIR")