import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm
from time import time
import os
import torch
import torch.optim as optim
from util import save_checkpoint, my_eval_with_dynamic_thresh
from finetune_model import ft_12lead_SHECGNet, ft_all_SHECGNet, ft_st_SHECGNet, ft_12lead_SHECGNet_zero
from sklearn.model_selection import train_test_split
import torch.nn as nn
from torch.utils.data import DataLoader
from dataPro.ptb_process import PTB_12lead_cls_Dataset, select_dataset, CPSC_12lead_cls_Dataset
from loss import DistillationLoss, CosineSimilarityDistillation, AsymmetricLossMultiLabel

parser = argparse.ArgumentParser()

parser.add_argument('--epochs', type=int, default=31, help='maximum number of epochs')
parser.add_argument('--num_workers', type=int, default=12, help='num_workers')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--weight_decay', type=float, default=0.00001, help='weight decay')
parser.add_argument('--CL_temp', type=float, default=0.5, help='alpha in supervised_contrastive')
parser.add_argument('--CL_alpha', type=float, default=0.5, help='alpha in supervised_contrastive')

parser.add_argument('--n_classes', type=int, default=9, help='the number of classes')
# parser.add_argument('--experiment_title', type=str, default="Net1D_dense", help='the title of the experiment')
parser.add_argument('--experiment_title', type=str, default="Net1D_dense_distill", help='the title of the experiment')

# parser.add_argument('--batch_size', type=int, default=2, help='batch size')
# parser.add_argument('--ptb_ecg_path', type=str, default='D:/study_notebook/DeepStudy_jupyter/data/raw/',help='the address od ECG dataset')
# parser.add_argument('--ptb_info_path', type=str, default='D:/study_notebook/DeepStudy_jupyter/data/raw/ptb_5class_test.csv', help='the address od ECG dataset')
# parser.add_argument("--logfile", type=str, default='./log/train_log', help="is to store the train log")

parser.add_argument('--batch_size', type=int, default=32, help='batch size')
# parser.add_argument('--ptb_ecg_path', type=str, default='/root/autodl-tmp/data/ptb/',help='the address od ECG dataset')
# parser.add_argument('--ptb_info_path', type=str, default='/root/autodl-tmp/data/ptb/ptb_info_class.csv', help='the address od ECG dataset')
parser.add_argument('--cpsc_ecg_path', type=str, default='/root/autodl-tmp/data/cpsc/CPSC_500Hz/',help='the address od ECG dataset')
parser.add_argument('--cpsc_info_path', type=str, default='/root/autodl-tmp/data/cpsc/cpsc_info_class.csv', help='the address od ECG dataset')
parser.add_argument("--logfile", type=str, default='./log/train_log', help="is to store the train log")

args = parser.parse_args()

if __name__ == '__main__':

    early_stop_lr = 1e-6
    Epochs = args.epochs
    saved_dir = './res/eval/'
    timestamp = int(time())  # 获取当前时间戳（整数）
    print("当前时间戳为：%d" % timestamp)
    logfile = f"{args.logfile}_{timestamp}"

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    pth = "checkpoint/12_lead_ECGFounder.pth"
    model,optimizer = ft_12lead_SHECGNet(device, pth, args.n_classes, criterion=asl_loss,linear_prob=True)
    df_label = pd.read_csv(args.cpsc_info_path)
    train_df, val_df, test_df = select_dataset(df_label)
    # train_dataset = PTB_12lead_cls_Dataset(ecg_path=args.ptb_ecg_path, labels_df=train_df)
    # val_dataset = PTB_12lead_cls_Dataset(ecg_path=args.ptb_ecg_path, labels_df=val_df)
    # test_dataset = PTB_12lead_cls_Dataset(ecg_path=args.ptb_ecg_path, labels_df=test_df)

    train_dataset = CPSC_12lead_cls_Dataset(ecg_path=args.cpsc_ecg_path, labels_df=train_df)
    val_dataset = CPSC_12lead_cls_Dataset(ecg_path=args.cpsc_ecg_path, labels_df=val_df)
    test_dataset = CPSC_12lead_cls_Dataset(ecg_path=args.cpsc_ecg_path, labels_df=test_df)

    # Example DataLoader usage
    trainloader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True)
    valloader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    testloader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    # optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.1, mode='max', verbose=True,min_lr=1e-6)

    ### train model
    best_val_auroc = 0.
    step = 0
    current_lr = args.lr
    all_res = []
    best_res = []
    pos_neg_counts = {}
    total_steps_per_epoch = len(trainloader)
    eval_steps = total_steps_per_epoch
    mylog = open(logfile + '.log', 'w')
    tic = time()
    total_steps_per_epoch = len(trainloader)
    print("实验名称："+args.experiment_title, file=mylog)

    for epoch in range(Epochs):
        train_signal_loss=0
        train_image_loss=0
        train_fea_loss=0
        all_gt = []
        all_pred_prob = []
        signal_all_pred_prob = []

        # val
        model.eval()
        prog_iter_val = tqdm(valloader, desc="Validation", leave=False, position=0)

        with torch.no_grad():
            for batch_idx, batch in enumerate(prog_iter_val):
                signal, ecgImage, labels = tuple(t.to(device) for t in batch)
                outputs = model(signal, ecgImage)
                logits = outputs["image_output"]
                pred = torch.sigmoid(logits)
                all_pred_prob.append(pred.cpu().data.numpy())
                all_gt.append(labels.cpu().data.numpy())

                signal_logits = outputs["signal_output"]
                signal_pred = torch.sigmoid(signal_logits)
                signal_all_pred_prob.append(signal_pred.cpu().data.numpy())

    print('Finish!', file=mylog)
    print("当前时间戳为：%d" % timestamp)
    print("当前时间戳为：%d" % timestamp, file=mylog)
    print('Finish!')
    mylog.close()
