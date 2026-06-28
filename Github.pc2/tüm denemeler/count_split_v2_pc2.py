import os

base = r"C:\roi_3class_split_v2"

for split in ["train","val","test"]:

    print("\n", split.upper())

    for cls in ["AD","CN","MCI"]:

        folder = os.path.join(
            base,
            split,
            cls
        )

        print(
            cls,
            len(os.listdir(folder))
        )