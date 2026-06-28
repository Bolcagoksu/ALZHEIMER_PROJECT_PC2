import os
import shutil
import random
import re

# ====================================
# PC2 PATHS
# ====================================

input_folder = r"C:\roi_3class_dataset"

output_folder = r"C:\roi_3class_split"

# ====================================
# SPLIT RATIOS
# ====================================

train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15

random.seed(42)

classes = ["AD", "CN", "MCI"]

# ====================================
# CREATE OUTPUT FOLDERS
# ====================================

for split in ["train", "val", "test"]:

    for cls in classes:

        os.makedirs(
            os.path.join(output_folder, split, cls),
            exist_ok=True
        )

# ====================================
# PATIENT LEVEL SPLIT
# ====================================

for cls in classes:

    class_folder = os.path.join(
        input_folder,
        cls
    )

    patient_dict = {}

    for file in os.listdir(class_folder):

        match = re.search(
            r"(\d+_S_\d+)",
            file
        )

        if not match:
            continue

        patient_id = match.group(1)

        if patient_id not in patient_dict:

            patient_dict[patient_id] = []

        patient_dict[patient_id].append(file)

    patients = list(patient_dict.keys())

    random.shuffle(patients)

    total = len(patients)

    train_end = int(total * train_ratio)

    val_end = int(
        total * (train_ratio + val_ratio)
    )

    train_patients = patients[:train_end]

    val_patients = patients[
        train_end:val_end
    ]

    test_patients = patients[val_end:]

    split_map = {

        "train": train_patients,

        "val": val_patients,

        "test": test_patients
    }

    for split_name, plist in split_map.items():

        for patient_id in plist:

            for file in patient_dict[patient_id]:

                src = os.path.join(
                    class_folder,
                    file
                )

                dst = os.path.join(
                    output_folder,
                    split_name,
                    cls,
                    file
                )

                shutil.copy(
                    src,
                    dst
                )

                print(
                    file,
                    "->",
                    split_name,
                    cls
                )

print("\n🔥 PC2 ROI_3CLASS_SPLIT HAZIR")