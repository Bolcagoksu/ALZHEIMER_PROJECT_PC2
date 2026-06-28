import os
import re

# =========================
# PC2 PATH
# =========================

base_folder = r"C:\roi_labeled_dataset"

classes = ["AD", "CN", "MCI"]

print("\n===== HASTA SAYILARI =====\n")

for cls in classes:

    folder = os.path.join(base_folder, cls)

    patient_ids = set()

    for file in os.listdir(folder):

        match = re.search(r"(\d+_S_\d+)", file)

        if match:

            patient_ids.add(match.group(1))

    print(f"{cls} : {len(patient_ids)} hasta")

print("\n🔥 BİTTİ")