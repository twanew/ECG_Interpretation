import os

import numpy as np
import pandas as pd
import torch
import wfdb
import ast

from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from torch.utils.data import Dataset, DataLoader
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


def select_dataset(Y):
    train_df = Y[Y['strat_fold'].between(0, 8)]
    val_df = Y[Y['strat_fold'] == 9]
    test_df = Y[Y['strat_fold'] == 10]
    return train_df, val_df, test_df


def select_ptb_dataset(Y, v=3, t=4):
    val_df = Y[Y['strat_fold'] == v].copy()
    test_df = Y[Y['strat_fold'] == t].copy()
    train_df = Y[(Y['strat_fold'] != v) & (Y['strat_fold'] != t)].copy()

    return train_df, val_df, test_df

def imagePro(image_path):
    ecgImage = Image.open(image_path).convert("RGB")
    # original_width, original_height = ecgImage.size
    # left = 0
    # upper = original_height-1280  # 关键：上边界设为200，裁掉0-200的区域
    # right = original_width
    # lower = original_height

    # 4. 执行裁剪
    # cropped_img = ecgImage.crop((left, upper, right, lower))
    transform_resnet50 = transforms.Compose([
        # transforms.RandomRotation(degrees=5),
        # #2. 颜色抖动（核心需求，参数适中避免失真）
        # transforms.ColorJitter(
        #     brightness=0.2,  # 亮度±20%
        #     contrast=0.2,  # 对比度±20%
        #     saturation=0.1,  # 饱和度±10%
        # ),
        # ImgaugColorTemperature(temp_range=(2700, 9000), p=0.6),
        # # # 3. 随机高斯噪声（核心需求，50%概率添加轻微噪声）
        # RandomGaussianNoise(mean=0.0, std_range=(0.0, 0.05), p=0.6),
        # transforms.Resize((320,520)),
        # transforms.Resize((640, 1100)),
        # transforms.Resize((320, 520)),

        transforms.ToTensor(),  # 转Tensor：(H,W,C)→(C,H,W)，像素值0-255→0.0-1.0（float32）
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    img_tensor = transform_resnet50(ecgImage)

    return img_tensor

class PTB_12lead_cls_Dataset(Dataset):
    def __init__(self, ecg_path, labels_df, transform=None):
        """
        Args:
            labels_df (DataFrame): DataFrame containing the annotations.
            data_dir (str): Directory path containing the numpy data files.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.labels_df = labels_df
        self.transform = transform
        self.ecg_path = ecg_path
        self.input_leads = ['I', 'II', 'III', 'aVR', 'aVF', 'aVL', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.new_leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.lead_indices = [self.input_leads.index(lead) for lead in self.new_leads]
        self.labels_df = self.labels_df.dropna(subset=["label"])
        self.labels_df["label"] = self.labels_df["label"].apply(ast.literal_eval)

    def __len__(self):
        return len(self.labels_df)

    def z_score_normalization(self, signal):
        return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

    def check_nan_in_array(self, arr):
        contains_nan = np.isnan(arr).any()
        return contains_nan

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        result = 0
        #取出心电图存放地址
        hash_file_name = str(self.labels_df.iloc[idx]["filename_hr"])
        #取出心电图对应的类别
        labels = self.labels_df.iloc[idx]["label"]
        labels = torch.tensor(labels, dtype=torch.float32)
        #按照心电图的地址取出心电图
        data = [wfdb.rdsamp(self.ecg_path + hash_file_name)]
        data = np.array([signal for signal, meta in data])
        data = data.astype(np.float32)
        data = np.nan_to_num(data, nan=0)
        result = self.check_nan_in_array(data)
        if result != 0:
            print(hash_file_name)
        data = data.squeeze(0)
        data = np.transpose(data, (1, 0))
        data = data[self.lead_indices, :]
        signal = self.z_score_normalization(data)
        signal = torch.FloatTensor(signal)

        #--------------image--------------------
        ecgImage = imagePro(self.ecg_path + "records500_200ppi_pro"+hash_file_name[-15:-2] + "hr-0.png")
        # ecgImage = imagePro(self.ecg_path + "imageTest" + hash_file_name[-9:-2] + "lr-0.png")

        if labels.dim() == 0:
            labels = labels.unsqueeze(0)

        return signal, ecgImage, labels

class CPSC_12lead_cls_Dataset(Dataset):
    def __init__(self, ecg_path, labels_df, transform=None):
        """
        Args:
            labels_df (DataFrame): DataFrame containing the annotations.
            data_dir (str): Directory path containing the numpy data files.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.labels_df = labels_df
        self.transform = transform
        self.ecg_path = ecg_path
        self.input_leads = ['I', 'II', 'III', 'aVR', 'aVF', 'aVL', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.new_leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.lead_indices = [self.input_leads.index(lead) for lead in self.new_leads]
        self.labels_df = self.labels_df.dropna(subset=["label"])
        self.labels_df["label"] = self.labels_df["label"].apply(ast.literal_eval)

    def __len__(self):
        return len(self.labels_df)

    def z_score_normalization(self, signal):
        return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

    def check_nan_in_array(self, arr):
        contains_nan = np.isnan(arr).any()
        return contains_nan

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        result = 0
        #取出心电图存放地址
        hash_file_name = str(self.labels_df.iloc[idx]["Recording"])
        #取出心电图对应的类别
        labels = self.labels_df.iloc[idx]["label"]
        labels = torch.tensor(labels, dtype=torch.float32)
        #按照心电图的地址取出心电图
        data = [wfdb.rdsamp(self.ecg_path + hash_file_name)]
        data = np.array([signal for signal, meta in data])
        data = data.astype(np.float32)
        data = np.nan_to_num(data, nan=0)
        result = self.check_nan_in_array(data)
        if result != 0:
            print(hash_file_name)
        data = data.squeeze(0)
        data = np.transpose(data, (1, 0))
        data = data[:, :5000]
        data = data[self.lead_indices, :]
        signal = self.z_score_normalization(data)
        signal = torch.FloatTensor(signal)

        #--------------image--------------------
        ecgImage = imagePro("/root/autodl-tmp/data/cpsc/cpsc500_200ppi_pro/"+hash_file_name + "-0.png")
        # ecgImage = imagePro(self.ecg_path + "imageTest" + hash_file_name[-9:-2] + "lr-0.png")

        if labels.dim() == 0:
            labels = labels.unsqueeze(0)

        return signal, ecgImage, labels