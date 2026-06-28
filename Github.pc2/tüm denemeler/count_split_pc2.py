import os

base = r"C:\roi_3class_split"

for split in ["train","val","test"]:

    print("\n====================")
    print(split.upper())

    for cls in ["AD","CN","MCI"]:

        folder = os.path.join(
            base,
            split,
            cls
        )

        count = len([
            f for f in os.listdir(folder)
            if f.endswith(".png")
        ])

        print(cls, count)