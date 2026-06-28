import os

base = r"C:\stack5_3class_split"

for split in ["train", "val", "test"]:

    print("\n" + "="*20)
    print(split.upper())

    for cls in ["AD", "CN", "MCI"]:

        folder = os.path.join(
            base,
            split,
            cls
        )

        print(
            cls,
            len(os.listdir(folder))
        )