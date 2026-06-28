import os
import shutil
import re

# ==================================
# PATHS
# ==================================

stack5_folder = r"C:\stack5_dataset"

roi3_folder = r"C:\roi_3class_dataset"

output_folder = r"C:\stack5_3class_dataset"

# ==================================
# OUTPUT
# ==================================

for cls in ["AD", "CN", "MCI"]:

    os.makedirs(
        os.path.join(output_folder, cls),
        exist_ok=True
    )

# ==================================
# SUBJECT -> CLASS MAP
# ==================================

subject_class = {}

for cls in ["AD", "CN", "MCI"]:

    class_folder = os.path.join(
        roi3_folder,
        cls
    )

    for file in os.listdir(class_folder):

        match = re.search(
            r"(\d+_S_\d+)",
            file
        )

        if match:

            subject_id = match.group(1)

            subject_class[
                subject_id
            ] = cls

# ==================================
# COPY NPY FILES
# ==================================

count = 0

for file in os.listdir(stack5_folder):

    if not file.endswith(".npy"):
        continue

    match = re.search(
        r"(\d+_S_\d+)",
        file
    )

    if not match:
        continue

    subject_id = match.group(1)

    if subject_id not in subject_class:
        continue

    cls = subject_class[
        subject_id
    ]

    src = os.path.join(
        stack5_folder,
        file
    )

    dst = os.path.join(
        output_folder,
        cls,
        file
    )

    shutil.copy(
        src,
        dst
    )

    count += 1

print("\nTOPLAM:", count)

print("🔥 PC2 STACK5_3CLASS_DATASET HAZIR")