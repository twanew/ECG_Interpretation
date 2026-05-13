import os
import cv2
import numpy as np
from multiprocessing import Pool, cpu_count
from imgaug import augmenters as iaa
import torchvision.transforms as transforms
from PIL import Image
import torch

# 配置文件夹路径
input_folder = "/root/autodl-tmp/data/cpsc/cpsc500_200ppi"
output_folder = "/root/autodl-tmp/data/cpsc/cpsc500_200ppi_pro"

# 创建输出文件夹
os.makedirs(output_folder, exist_ok=True)


# ---------------------- 优化的数据增强类 ----------------------
class RandomGaussianNoise:
    def __init__(self, mean=0.0, std_range=(0.0, 0.05), p=0.5):
        self.mean = mean
        self.std_min, self.std_max = std_range
        self.p = p

    def __call__(self, img_np):
        """
        直接处理numpy数组（避免PIL↔Tensor转换）
        img_np: HWC格式，RGB，取值范围0-255
        """
        if np.random.random() < self.p:
            # 随机生成标准差
            std = np.random.uniform(self.std_min, self.std_max) * 255  # 适配0-255范围
            # 生成高斯噪声
            noise = np.random.normal(self.mean, std, img_np.shape).astype(np.float32)
            # 添加噪声并限制范围
            img_np = np.clip(img_np.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img_np


class ImgaugColorTemperature:
    def __init__(self, temp_range=(2700, 9000), p=0.5):
        self.p = p
        # 预初始化增强器，避免重复创建
        self.aug = iaa.Sometimes(p, iaa.ChangeColorTemperature(temp_range))

    def __call__(self, img_np):
        return self.aug(image=img_np)


# ---------------------- 单张图片处理函数（适配多进程） ----------------------
def process_single_image(args):
    """
    多进程处理的单张图片函数
    args: (filename, input_folder, output_folder, transforms_pipeline)
    """
    filename, input_folder, output_folder, aug_pipeline = args
    input_path = os.path.join(input_folder, filename)
    output_path = os.path.join(output_folder, filename)

    # 1. 使用OpenCV快速读取图片（比PIL快3-5倍）
    img = cv2.imread(input_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转RGB
    original_height, original_width = img.shape[:2]

    # 2. 裁剪（OpenCV格式：y1, y2, x1, x2）
    left = 60
    upper = original_height - 1280
    right = original_width - 60
    lower = original_height
    # 确保裁剪区域有效
    upper = max(0, upper)
    left = max(0, left)
    cropped_img = img[upper:lower, left:right, :]

    # 3. 执行数据增强
    for aug in aug_pipeline:
        cropped_img = aug(cropped_img)

    # 4. 转换为PIL用于保存（或直接用cv2保存）
    final_img = Image.fromarray(cropped_img)
    # 保存时关闭压缩，提升速度
    final_img.save(output_path)

    return f"成功: {output_path}"



# ---------------------- 批量处理主函数 ----------------------
if __name__ == "__main__":
    # 筛选PNG文件
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.png')]
    print(f"待处理图片数量: {len(image_files)}")


    # 定义数据增强流水线（基于numpy，无PIL/Tensor转换）
    def build_aug_pipeline():
        # 旋转（基于imgaug，比torchvision更快）
        rotate_aug = iaa.Sometimes(1.0, iaa.Affine(rotate=(-5, 5)))
        # 色温增强
        color_temp_aug = ImgaugColorTemperature(temp_range=(2700, 9000), p=0.6)
        # 高斯噪声
        noise_aug = RandomGaussianNoise(mean=0.0, std_range=(0.0, 0.05), p=0.6)

        # 缩放（OpenCV的INTER_LINEAR比PIL更快）
        def resize_aug(img_np):
            return cv2.resize(img_np, (1100, 640), interpolation=cv2.INTER_LINEAR)

        return [rotate_aug, color_temp_aug, noise_aug, resize_aug]


    aug_pipeline = build_aug_pipeline()

    # 配置多进程（使用CPU核心数-2，避免占满资源）
    num_workers = min(cpu_count() - 2, 14)  # 16核CPU用14个进程
    print(f"使用 {num_workers} 个进程处理")

    # 构建参数列表
    process_args = [(f, input_folder, output_folder, aug_pipeline) for f in image_files]

    # 多进程处理
    with Pool(num_workers) as pool:
        # 异步处理并获取结果
        results = pool.imap_unordered(process_single_image, process_args, chunksize=10)
        # 打印处理结果
        for res in results:
            print(res)

    print("所有图片处理完成！")