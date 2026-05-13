import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm
from time import time
import os
import torch
import torch.optim as optim
from util import save_checkpoint, my_eval_with_dynamic_thresh
from finetune_model import ft_12lead_SHECGNet, ft_all_SHECGNet, ft_st_SHECGNet, ft_12lead_SHECGNet_zero, \
    ft_12lead_imageNet_zero
from sklearn.model_selection import train_test_split
import torch.nn as nn
from torch.utils.data import DataLoader
from dataPro.ptb_process import PTB_12lead_cls_Dataset, select_dataset, CPSC_12lead_cls_Dataset, select_ptb_dataset
from loss import DistillationLoss, CosineSimilarityDistillation, AsymmetricLossMultiLabel

parser = argparse.ArgumentParser()

parser.add_argument('--epochs', type=int, default=31, help='maximum number of epochs')
parser.add_argument('--num_workers', type=int, default=12, help='num_workers')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--weight_decay', type=float, default=0.00001, help='weight decay')
parser.add_argument('--CL_temp', type=float, default=0.5, help='alpha in supervised_contrastive')
parser.add_argument('--CL_alpha', type=float, default=0.5, help='alpha in supervised_contrastive')

parser.add_argument('--n_classes', type=int, default=44, help='the number of classes')
# parser.add_argument('--experiment_title', type=str, default="Net1D_dense", help='the title of the experiment')
parser.add_argument('--experiment_title', type=str, default="44class_resnet34_origin", help='the title of the experiment')

# parser.add_argument('--batch_size', type=int, default=2, help='batch size')
# parser.add_argument('--ptb_ecg_path', type=str, default='D:/study_notebook/DeepStudy_jupyter/data/raw/',help='the address od ECG dataset')
# parser.add_argument('--ptb_info_path', type=str, default='D:/study_notebook/DeepStudy_jupyter/data/raw/ptb_5class_test.csv', help='the address od ECG dataset')
# parser.add_argument("--logfile", type=str, default='./log/train_log', help="is to store the train log")

parser.add_argument('--batch_size', type=int, default=32, help='batch size')
parser.add_argument('--ptb_ecg_path', type=str, default='/root/autodl-tmp/data/ptb/',help='the address od ECG dataset')
parser.add_argument('--ptb_info_path', type=str, default='/root/autodl-tmp/data/ptb/ptb_info_class.csv', help='the address od ECG dataset')
parser.add_argument("--logfile", type=str, default='./ptb_log/ptb_lastest_log', help="is to store the train log")

args = parser.parse_args()

if __name__ == '__main__':

    early_stop_lr = 1e-6
    Epochs = args.epochs
    saved_dir = './res/ptb_final_eval/'
    timestamp = int(time())  # 获取当前时间戳（整数）
    print("当前时间戳为：%d" % timestamp)
    logfile = f"{args.logfile}_{timestamp}"
    tasks = {'1AVB': 80, '2AVB': 1, '3AVB': 2, 'ALMI': 29, 'AMI': 35, 'ANEUR': 10, 'ASMI': 236, 'CLBBB': 54, 'CRBBB': 54, 'DIG': 18, 'EL': 9, 'ILBBB': 8, 'ILMI': 48, 'IMI': 268, 'INJAL': 14, 'INJAS': 22, 'INJIL': 2, 'INJIN': 2, 'INJLA': 2, 'IPLMI': 5, 'IPMI': 3, 'IRBBB': 112, 'ISCAL': 66, 'ISCAN': 4, 'ISCAS': 17, 'ISCIL': 18, 'ISCIN': 22, 'ISCLA': 14, 'ISC_': 128, 'IVCD': 79, 'LAFB': 163, 'LAO/LAE': 42, 'LMI': 20, 'LNGQT': 11, 'LPFB': 18, 'LVH': 214, 'NDT': 183, 'NORM': 964, 'NST_': 77, 'PMI': 2, 'RAO/RAE': 10, 'RVH': 12, 'SEHYP': 3, 'WPW': 8}

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    criterion = nn.BCEWithLogitsLoss()
    disLoss = DistillationLoss()
    feadis_loss = CosineSimilarityDistillation(temperature=3.0)
    asl_loss = AsymmetricLossMultiLabel(HML=True)

    # pth = "checkpoint/12_lead_ECGFounder.pth"
    # model,optimizer = ft_12lead_SHECGNet(device, pth, args.n_classes, criterion=asl_loss,linear_prob=True)
    # pth = os.path.join(saved_dir, "Net1D_SE_asl.pth") #加载教师参数，不包括代理
    # pth = os.path.join(saved_dir, "Net1d_SE0.7_criterion.pth")  #加载全部教师参数，包括代理
    # pth = os.path.join(saved_dir, "net1d_resnet34_cerition_kl_lastest.pth")  # 加载教师参数，不包括代理
    pth = os.path.join(saved_dir, "ptb_net1d_se1.0_asl.pth")

    # model,optimizer = ft_12lead_SHECGNet_zero(device, pth, args.n_classes,asl_loss)
    model,optimizer = ft_12lead_imageNet_zero(device, args.n_classes)
    df_label = pd.read_csv(args.ptb_info_path)
    if 'diagnostic_label' in df_label.columns:
        df_label = df_label.rename(columns={'diagnostic_label': 'label'})
    train_df, val_df, test_df = select_dataset(df_label)
    train_dataset = PTB_12lead_cls_Dataset(ecg_path=args.ptb_ecg_path, labels_df=train_df)
    val_dataset = PTB_12lead_cls_Dataset(ecg_path=args.ptb_ecg_path, labels_df=val_df)
    test_dataset = PTB_12lead_cls_Dataset(ecg_path=args.ptb_ecg_path, labels_df=test_df)

    # Example DataLoader usage
    trainloader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True)
    valloader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    testloader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    # optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.1, mode='max', verbose=True,min_lr=1e-6)

    ### train model
    no_optim=0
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

    res_best=[]
    res_best_auroc=[]
    res_best_sens=[]
    res_best_spec=[]
    res_best_prec = []
    res_best_f1=[]
    res_best_auprc=[]
    best_thre=[]

    for epoch in range(Epochs):
        train_signal_loss=0
        train_image_loss=0
        train_fea_loss=0
        all_gt = []
        all_pred_prob = []
        signal_all_pred_prob = []
        image_fea_all_pred_prob = []
        asl_loss.update_adaptive_weight(epoch)
        ### train
        for batch in tqdm(trainloader, desc='Training'):
            signal, ecgImage, labels = tuple(t.to(device) for t in batch)
            outputs = model(signal,ecgImage)
            #---------------------------------------------------------
            # signal_loss = asl_loss(outputs["signal_output"], labels)
            # fea_loss = disLoss.compute_loss(outputs["image_output"], outputs["signal_output"], labels)
            image_loss = criterion(outputs["image_output"], labels)
            # ---------------------------------------------------------
            # signal_loss = asl_loss(outputs["signal_output"], labels)
            # image_loss = asl_loss(outputs["image_output"], labels)
            # image_loss = disLoss.compute_loss(outputs["image_output"],outputs["signal_output"], labels)
            # fea_loss = disLoss.attn_loss(outputs["image_fea"],outputs["cross_fea"])
            # fea_loss = feadis_loss.compute_loss(outputs["image_fea"],outputs["cross_fea"])
            total_loss = image_loss
            # total_loss = signal_loss
            signal_loss=0.01
            fea_loss=0.01
            # image_loss=0.01
            # total_loss = signal_loss+image_loss
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            step += 1
            train_signal_loss += signal_loss
            train_image_loss += image_loss
            train_fea_loss += fea_loss

            logits = outputs["image_output"]
            pred = torch.sigmoid(logits)
            all_pred_prob.append(pred.cpu().data.numpy())
            all_gt.append(labels.cpu().data.numpy())

            signal_logits = outputs["cross_fea"]
            signal_pred = torch.sigmoid(signal_logits)
            signal_all_pred_prob.append(signal_pred.cpu().data.numpy())
    #-------------------------------------删除-------------------------------------------------
            image_fea_logits = outputs["image_fea"]
            image_fea_pred = torch.sigmoid(image_fea_logits)
            image_fea_all_pred_prob.append(image_fea_pred.cpu().data.numpy())
    # ----------------------------------------------------------------------------------------
        all_pred_prob = np.concatenate(all_pred_prob)
        all_gt = np.concatenate(all_gt)
        all_gt = np.array(all_gt)
        train_res_val, _, _, _, _, _, _, _ = my_eval_with_dynamic_thresh(all_gt, all_pred_prob, 1, is_test=False,
                                                                      is_image=True,timestamp=timestamp)
        signal_all_pred_prob = np.concatenate(signal_all_pred_prob)
        train_signal_val, _, _, _, _, _, _, _  = my_eval_with_dynamic_thresh(all_gt, signal_all_pred_prob, 1, is_test=False,
                                                                   is_image=False,timestamp=timestamp)
        image_fea_all_pred_prob = np.concatenate(image_fea_all_pred_prob)
        train_image_fea_val, _, _, _, _, _, _, _  = my_eval_with_dynamic_thresh(all_gt, image_fea_all_pred_prob, 1,
                                                 is_test=False,is_image=False,timestamp=timestamp)
        train_signal_loss /= total_steps_per_epoch
        train_image_loss /= total_steps_per_epoch
        train_fea_loss /= total_steps_per_epoch
        print('********', file=mylog)
        print('epoch:', epoch, 'time:', int(time() - tic), file=mylog)
        print('signal_train_loss:', train_signal_loss, file=mylog)
        print('image_train_loss:', train_image_loss, file=mylog)
        print('fea_train_loss:', train_fea_loss, file=mylog)
        print('********')
        print('epoch:', epoch, '    time:', int(time() - tic))
        print('signal_train_loss:', train_signal_loss)
        print('image_train_loss:', train_image_loss)
        print('fea_train_loss:', train_fea_loss)

        if step % eval_steps == 0:

            # val
            model.eval()
            prog_iter_val = tqdm(valloader, desc="Validation", leave=False, position=0)
            all_gt = []
            all_pred_prob = []
            signal_all_pred_prob = []
            image_fea_all_pred_prob = []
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
                    # -------------------------------------删除-------------------------------------------------
                    image_fea_logits = outputs["image_fea"]
                    image_fea_pred = torch.sigmoid(image_fea_logits)
                    image_fea_all_pred_prob.append(image_fea_pred.cpu().data.numpy())
        # ----------------------------------------------------------------------------------------
            all_pred_prob = np.concatenate(all_pred_prob)
            all_gt = np.concatenate(all_gt)
            all_gt = np.array(all_gt)
            res_val, res_val_auroc, res_test_sens, res_test_spec, res_test_prec, res_test_f1, res_test_auprc, thre = my_eval_with_dynamic_thresh(
                all_gt, all_pred_prob,epoch,is_test=False,is_image=True,timestamp=timestamp)
            val_auroc = res_val

            signal_all_pred_prob = np.concatenate(signal_all_pred_prob)
            signal_res_val, _, _, _, _, _, _, _  = my_eval_with_dynamic_thresh(all_gt, signal_all_pred_prob,epoch,is_test=False,
                                                                           is_image=False,timestamp=timestamp)
            image_fea_all_pred_prob = np.concatenate(image_fea_all_pred_prob)
            image_fea_val, _, _, _, _, _, _, _  = my_eval_with_dynamic_thresh(all_gt, image_fea_all_pred_prob, 1,
                                                     is_test=False, is_image=False,timestamp=timestamp)
            # print('Epoch {} step {}, train: {:.4f}, val: {:.4f}'.format(epoch, step, train_res_val ,res_val), file=mylog)
            # print('Epoch {} step {}, train: {:.4f}, val: {:.4f}'.format(epoch, step, train_res_val, res_val))
            #
            # print('Epoch {} step {}, train: {:.4f}, val: {:.4f} '.format(epoch, step, train_signal_val, signal_res_val), file=mylog)
            # print('Epoch {} step {}, train: {:.4f}, val: {:.4f} '.format(epoch, step, train_signal_val, signal_res_val))

            ## test
            model.eval()
            prog_iter_test = tqdm(testloader, desc="Testing", leave=False, position=0)
            all_gt = []
            all_pred_prob = []
            signal_all_pred_prob = []
            image_fea_all_pred_prob = []
            with torch.no_grad():
                for batch_idx, batch in enumerate(prog_iter_test):
                    signal, ecgImage, labels = tuple(t.to(device) for t in batch)
                    outputs = model(signal, ecgImage)
                    logits = outputs["image_output"]
                    pred = torch.sigmoid(logits)
                    all_pred_prob.append(pred.cpu().data.numpy())  # list:list[0]:ndarray(32,71)
                    all_gt.append(labels.cpu().data.numpy())  # list:list[0]:ndarray(32,71,1)

                    signal_logits = outputs["signal_output"]
                    signal_pred = torch.sigmoid(signal_logits)
                    signal_all_pred_prob.append(signal_pred.cpu().data.numpy())
                    # -------------------------------------删除-------------------------------------------------
                    image_fea_logits = outputs["image_fea"]
                    image_fea_pred = torch.sigmoid(image_fea_logits)
                    image_fea_all_pred_prob.append(image_fea_pred.cpu().data.numpy())

            # ----------------------------------------------------------------------------------------
            all_pred_prob = np.concatenate(all_pred_prob)  # {ndarray:(219,71)}
            all_gt = np.concatenate(all_gt)  # {ndarray:(219,71,1)}
            all_gt = np.array(all_gt)
            res_test, res_test_auroc, res_test_sens, res_test_spec, res_test_prec, res_test_f1, res_test_auprc, thre = my_eval_with_dynamic_thresh(
                all_gt, all_pred_prob,epoch,is_test=True,is_image=True,timestamp=timestamp)
            print('Epoch {} step {}, train: {:.4f}, val: {:.4f}, test: {:.4f} '.format(epoch, step, train_res_val ,res_val, res_test), file=mylog)
            print('Epoch {} step {}, train: {:.4f}, val: {:.4f}, test: {:.4f} '.format(epoch, step, train_res_val, res_val, res_test))

            signal_all_pred_prob = np.concatenate(signal_all_pred_prob)
            signal_res_test, _, _, _, _, _, _, _  = my_eval_with_dynamic_thresh(all_gt, signal_all_pred_prob,1,is_test=True,
                                                                            is_image=False,timestamp=timestamp)
            print('Epoch {} step {}, train: {:.4f}, signal_val: {:.4f}, signal_test: {:.4f} '.format(epoch, step, train_signal_val, signal_res_val, signal_res_test), file=mylog)
            print('Epoch {} step {}, train: {:.4f}, signal_val: {:.4f}, signal_test: {:.4f} '.format(epoch, step, train_signal_val, signal_res_val, signal_res_test))

            image_fea_all_pred_prob = np.concatenate(image_fea_all_pred_prob)
            image_fea_test, _, _, _, _, _, _, _  = my_eval_with_dynamic_thresh(all_gt, image_fea_all_pred_prob, 1,
                                                     is_test=False, is_image=False,timestamp=timestamp)
            print('Epoch {} step {}, train: {:.4f}, signal_val: {:.4f}, signal_test: {:.4f} '.format(epoch, step,
                                                                                                     train_image_fea_val,
                                                                                                     image_fea_val,
                                                                                                     image_fea_test),
                                                                                                        file=mylog)
            print('Epoch {} step {}, train: {:.4f}, image_fea_val: {:.4f}, image_fea_test: {:.4f} '.format(epoch, step,
                                                                                                     train_image_fea_val,
                                                                                                     image_fea_val,
                                                                                                     image_fea_test))

            ## save model and res

            is_best = bool(val_auroc > best_val_auroc)
            if is_best:
                res_best_auroc = res_test_auroc
                res_best_sens = res_test_sens
                res_best_spec = res_test_spec
                res_best_prec = res_test_prec
                res_best_f1 = res_test_f1
                res_best_auprc = res_test_auprc
                best_thre = thre

                no_optim = 0
                best_val_auroc = val_auroc
                print('==> Saving a new val best!', file=mylog)
                print('==> Saving a new val best!')
                save_checkpoint({
                    'epoch': epoch,
                    'step': step,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'val_auroc': val_auroc,
                }, saved_dir, args.experiment_title+".pth")
            else:
                no_optim += 1
                if no_optim > 5:
                    print("=============加载权重==================")
                    checkpoint = torch.load(os.path.join(saved_dir, args.experiment_title+".pth"), map_location=device)
                    model.load_state_dict(checkpoint['state_dict'])
                    no_optim = 0


            for i, (task, value) in enumerate(tasks.items()):
                pos_count = value
                neg_count = len(test_df) - pos_count
                all_res.append(
                    [task, res_test_auroc[i], res_test_sens[i], res_test_spec[i], res_test_prec[i],res_test_f1[i], res_test_auprc[i],
                     thre[i], pos_count, neg_count])
                best_res.append(
                    [task, res_best_auroc[i], res_best_sens[i], res_best_spec[i], res_best_prec[i],res_best_f1[i], res_best_auprc[i],
                     best_thre[i], pos_count, neg_count])


            columns = ['Field_ID', 'AUROC', 'sensitivity', 'specificity', 'precisions','f1', 'auprc', 'thre', 'pos_num','neg_num']
            df = pd.DataFrame(all_res, columns=columns)
            df.to_csv(os.path.join(saved_dir, f'{args.experiment_title}_{timestamp}res.csv'), index=False, float_format='%.5f')
            df = pd.DataFrame(best_res, columns=columns)
            df.to_csv(os.path.join(saved_dir, f'{args.experiment_title}_{timestamp}best_res.csv'), index=False, float_format='%.5f')
            best_res=[]

            scheduler.step(val_auroc)
            ### early stop
            # current_lr = optimizer.param_groups[1]['lr']
            current_lr = optimizer.param_groups[0]['lr']
            if current_lr <= early_stop_lr:
                print("Early stop")
                print('Early stop!', file=mylog)
                print("当前时间戳为：%d" % timestamp)
                print("当前时间戳为：%d" % timestamp, file=mylog)
                mylog.close()
                exit()

            model.train()  # set back to train
    print('Finish!', file=mylog)
    print("当前时间戳为：%d" % timestamp)
    print("当前时间戳为：%d" % timestamp, file=mylog)
    print('Finish!')
    mylog.close()
