import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from imgaug import augmenters as iaa

class RandomGaussianNoise:
    def __init__(self, mean=0.0, std_range=(0.0, 0.05), p=0.5):
        """
        随机添加高斯噪声
        :param mean: 噪声均值，通常设为0
        :param std_range: 噪声标准差范围（随机取值），控制噪声强度（0.05为轻微噪声，0.1为中等）
        :param p: 应用高斯噪声的概率
        """
        self.mean = mean
        self.std_min, self.std_max = std_range
        self.p = p

    def __call__(self, img):
        # 以概率p决定是否添加噪声
        if torch.rand(1) < self.p:
            # 将PIL图像转为张量（需先转numpy再转张量，避免数据类型问题）
            img_tensor = transforms.ToTensor()(img)
            # 随机生成当前图像的噪声标准差
            std = torch.empty(1).uniform_(self.std_min, self.std_max).item()
            # 生成与图像形状相同的高斯噪声
            noise = torch.randn_like(img_tensor) * std + self.mean
            # 添加噪声并限制像素值在[0, 1]（避免像素值溢出）
            img_tensor = torch.clamp(img_tensor + noise, 0.0, 1.0)
            # 转回PIL图像，保持后续变换的兼容性
            img = transforms.ToPILImage()(img_tensor)
        return img

class ImgaugColorTemperature:
    def __init__(self, temp_range=(2700, 9000), p=0.5):
        self.temp_range = temp_range
        self.p = p
        self.aug = iaa.Sometimes(p, iaa.ChangeColorTemperature(temp_range))

    def __call__(self, img):
        img_np = np.array(img)
        img_np_aug = self.aug(image=img_np)
        return Image.fromarray(img_np_aug)

def imagePro(image_path):
    ecgImage = Image.open(image_path).convert("RGB")
    original_width, original_height = ecgImage.size
    left = 60
    upper = original_height-1280  # 关键：上边界设为200，裁掉0-200的区域
    right = original_width-60
    lower = original_height

    # 4. 执行裁剪
    ecgImage = ecgImage.crop((left, upper, right, lower))

    # transform_resnet50 = transforms.Compose([
    #     transforms.RandomRotation(degrees=5),
    #     # 2. 颜色抖动（核心需求，参数适中避免失真）
    #     transforms.ColorJitter(
    #         brightness=0.2,  # 亮度±20%
    #         contrast=0.2,  # 对比度±20%
    #         saturation=0.1,  # 饱和度±10%
    #     ),
    #     ImgaugColorTemperature(temp_range=(2700, 9000), p=0.9),
    #     # 3. 随机高斯噪声（核心需求，50%概率添加轻微噪声）
    #     RandomGaussianNoise(mean=0.0, std_range=(0.0, 0.05), p=0.9)
    #     # transforms.Resize((425,550))
    #     transforms.ToTensor(),  # 转Tensor：(H,W,C)→(C,H,W)，像素值0-255→0.0-1.0（float32）
    #     transforms.Normalize(
    #         mean=[0.485, 0.456, 0.406],
    #         std=[0.229, 0.224, 0.225]
    #     )
    # ])
    transform_resnet50 = transforms.Compose([
        transforms.RandomRotation(degrees=5),
        # 2. 颜色抖动（核心需求，参数适中避免失真）
        transforms.ColorJitter(
            brightness=0.2,  # 亮度±20%
            contrast=0.2,  # 对比度±20%
            saturation=0.1,  # 饱和度±10%
        ),
        ImgaugColorTemperature(temp_range=(2700, 9000), p=1.0),
        # 3. 随机高斯噪声（核心需求，50%概率添加轻微噪声）
        RandomGaussianNoise(mean=0.0, std_range=(0.0, 0.05), p=1.0),
        transforms.Resize((320,520)),
    ])
    img = transform_resnet50(ecgImage)

    img.save("D:/study_notebook/DeepStudy_jupyter/data/CPSC2018/crop_img.png")

imagePro("D:/study_notebook/DeepStudy_jupyter/data/CPSC2018/imageTest_1/A0008-0.png")