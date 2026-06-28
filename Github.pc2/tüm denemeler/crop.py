import os
import cv2

input_folder = r"C:\slices"
output_folder = r"C:\cropped"

os.makedirs(output_folder, exist_ok=True)

count = 0

for file in os.listdir(input_folder):
    if file.endswith(".png"):

        print("Processing:", file)  # 🔥 bunu ekledik

        img_path = os.path.join(input_folder, file)
        img = cv2.imread(img_path, 0)

        crop = img[80:180, 60:160]

        save_path = os.path.join(output_folder, file)
        cv2.imwrite(save_path, crop)

        count += 1

print("Toplam işlenen:", count)
print("CROP BİTTİ 🚀")