import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image
import requests
from io import BytesIO

from model.SHECGNet import SHECG_VizNet
from model.resnet50 import ResNet, BasicBlock


# --- 1. 定义 Grad-CAM 类 ---
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # 注册钩子
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx):
        self.model.zero_grad()
        output = self.model(x)

        # 如果是多标签，直接对对应索引的 logits 求导
        target_score = output[0,class_idx]
        probabilities = F.softmax(output[0], dim=0)
        print("\n转换后的概率：", probabilities)
        target_score.backward()

        # 计算通道权重 (Global Average Pooling)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # 加权求和得到热力图
        cam = torch.sum(weights * self.activations, dim=1).squeeze()

        # ReLU 激活并归一化
        cam = np.maximum(cam.detach().cpu().numpy(), 0)
        # ===================== 新增：压低 左下角 + 底部 区域 =====================
        #1. 定义参数（按需调整！）
        bottom_rows = 4  # 底部：最后2行（行8、9）
        left_cols = 9  # 左侧：前4列（列0-3）
        decay = 0.01  # 衰减系数：越小，区域值越小（0.1=变为原来1/10）

        # 2. 压低【整个底部区域】（最后2行，所有列）
        # cam[-4:, :] *= 0.1
        # cam[-5:-4, :] *= 0.5
        # 3. 额外压低【左下角区域】（底部2行 + 左侧4列，比底部更浅）
        # cam[:, :left_cols] *= decay
        # ======================================================================

        # threshold = 0.01  # 阈值可调：0.1~0.5 之间，数值越高，背景越干净
        # cam = np.where(cam < threshold, 0, cam)  # 低于阈值的全部设为0，高于阈值保留
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam

def load_weight(model, device, pth):
    checkpoint = torch.load(pth, map_location=device)
    extra_target_layers = ["down_image.weight","down_image.bias"]

    filtered_state_dict = {
        layer_name: weight_tensor
        for layer_name, weight_tensor in checkpoint['state_dict'].items()
        if layer_name.startswith("image") or layer_name in extra_target_layers # 只保留前缀为"signal"的层
    }
    model.load_state_dict(filtered_state_dict)

    model.to(device)

    return model

# --- 2. 图像预处理函数 ---
def preprocess_image(image_path):
    ecgImage = Image.open(image_path).convert("RGB")
    transform_resnet50 = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    img_tensor = transform_resnet50(ecgImage).unsqueeze(0)

    return ecgImage,img_tensor


def save_cam_result(img, mask, title, save_dir="results", file_name="cam_output.jpg"):
    """
    将热力图叠加在原图上并保存为图片文件
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 1. 准备原图 (224x224)
    img_array = np.array(img)

    # 2. 准备热力图
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)

    # 3. 叠加 (OpenCV 默认是 BGR，我们需要转换)
    # 这里的 0.5 是透明度因子，你可以调整它
    cam = heatmap.astype(np.float32) + img_array[:, :, ::-1].astype(np.float32)
    cam = cam / np.max(cam) * 255
    cam = np.uint8(cam)

    # 4. 保存
    save_path = os.path.join(save_dir, file_name)
    cv2.imwrite(save_path, cam)
    print(f"图像已保存至: {save_path}")

# --- 3. 主程序运行 ---
if __name__ == "__main__":
    device = 'cpu'
    pth = "D:/Temp/Edge_temp/resnet34_kl_asl.pth"
    model = SHECG_VizNet(n_classes=9)
    # load_weight(model,device,"D:/Temp/Edge_temp/resnet34_se0.85_kl_asl.pth")
    checkpoint = torch.load(pth, map_location=device)
    state_dict = checkpoint['state_dict']
    # print(state_dict.keys())
    model.load_state_dict(state_dict,strict=False)
    model.to(device)
    model.eval()

    # 目标层：ResNet34 的最后一层卷积层
    target_layer = model.imageFea.layer4[-1]
    grad_cam = GradCAM(model, target_layer)

    # 加载测试图 (一张包含猫和狗的图片)
    img_url = "D:/study_notebook/DeepStudy_jupyter/data/CPSC2018/imageTest/A0038-0.png"
    original_img, input_tensor = preprocess_image(img_url)

    # 假设：ImageNet 中索引 243 是 'bull mastiff' (狗), 282 是 'tabby cat' (猫)
    target_classes = [0]
    class_names = ["Dog (Bull Mastiff)", "Cat (Tabby)"]

    # plt.figure(figsize=(12, 5))

    # 循环可视化不同标签
    for i, cls_idx in enumerate(target_classes):
        mask = grad_cam(input_tensor, cls_idx)
        plt.subplot(1, 2, i + 1)
        save_cam_result(original_img, mask,
                        title=class_names[i],
                        save_dir="output_viz",
                        file_name=f"result2_0class_NORM.jpg")