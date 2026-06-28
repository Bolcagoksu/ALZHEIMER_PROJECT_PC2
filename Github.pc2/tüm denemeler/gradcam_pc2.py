import cv2
import numpy as np
import torch
import torch.nn as nn

from torchvision import models, transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ==================================
# DEVICE
# ==================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("DEVICE:", device)

# ==================================
# MODEL
# ==================================

model = models.resnet18()

num_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(num_features, 3)
)

model.load_state_dict(
    torch.load(
        r"C:\Users\yagmu\final_stack_resnet18_pc2.pth",
        map_location=device
    )
)

model.to(device)

model.eval()

print("MODEL YUKLENDI")

# ==================================
# IMAGE
# ==================================

image_path = r"C:\stack_3class_split\test\AD\reg_ADNI_033_S_0739_MR_MPR__GradWarp__B1_Correction__N3__Scaled_2_Br_20081003121834902_S16956_I119135.nii_z80_stack1.png"

img = cv2.imread(image_path)

img = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2RGB
)

rgb_img = img.astype(np.float32) / 255.0

img_resized = cv2.resize(
    img,
    (224,224)
)

input_tensor = transforms.ToTensor()(
    img_resized
)

input_tensor = input_tensor.unsqueeze(0)

input_tensor = input_tensor.to(device)

# ==================================
# PREDICTION
# ==================================

with torch.no_grad():

    output = model(input_tensor)

    pred = torch.argmax(
        output,
        dim=1
    )

print("TAHMIN SINIFI:", pred.item())

# ==================================
# GRADCAM
# ==================================

target_layers = [
    model.layer4[-1]
]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

grayscale_cam = cam(
    input_tensor=input_tensor
)[0]

rgb_img = cv2.resize(
    rgb_img,
    (224,224)
)

visualization = show_cam_on_image(
    rgb_img,
    grayscale_cam,
    use_rgb=True
)

# ==================================
# SAVE
# ==================================

cv2.imwrite(
    "gradcam_pc2.png",
    cv2.cvtColor(
        visualization,
        cv2.COLOR_RGB2BGR
    )
)

print("\nGRADCAM KAYDEDILDI")
print("DOSYA: gradcam_pc2.png")