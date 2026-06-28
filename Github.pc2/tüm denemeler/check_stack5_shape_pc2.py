import numpy as np
import os

folder = r"C:\stack5_3class_split\train\AD"

file = os.listdir(folder)[0]

path = os.path.join(folder, file)

arr = np.load(path)

print("DOSYA:", file)

print("SHAPE:", arr.shape)