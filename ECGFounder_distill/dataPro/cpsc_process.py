import os

import numpy as np
import pandas as pd
import wfdb
from scipy.io import loadmat
from sklearn.preprocessing import MultiLabelBinarizer

BIT_NAN_16 = -(2.**15)

def load_ecg_mat(record_path):
    mat_data = loadmat(f"{record_path}.mat")
    signals = mat_data['ECG'][0][0].item()
    return signals[2]

def load_ecg_dat():
    record_path = 'D:/study_notebook/DeepStudy_jupyter/data/raw/records500_2/00000/00001_hr'
    record = wfdb.rdrecord(record_path)
    signals = record.p_signal
    signals_1 = np.transpose(signals, (1, 0))
    # signals_3 = self.z_score_normalization(signals_1)
    # print("原始数据类型:", signals_3.dtype)
    return signals_1

def write_wfdb_file(ecg_frame, filename, write_dir):
    header_name, extn = os.path.splitext(filename+".hea")
    header = wfdb.rdheader(header_name)

    head, tail = os.path.split(filename)

    wfdb.wrsamp(record_name=tail,
                fs=header.fs, units=header.units,
                sig_name=header.sig_name, p_signal=ecg_frame.T, fmt=header.fmt,
                adc_gain=header.adc_gain, baseline=header.baseline,
                base_time=header.base_time, base_date=header.base_date,
                write_dir=write_dir, comments=header.comments)

# record_path='D:/study_notebook/DeepStudy_jupyter/data/CPSC2018/TrainingSet/A0001'
# outputdir='D:/study_notebook/DeepStudy_jupyter/data/CPSC2018/'
# ecg_frame = load_ecg_mat(record_path)
# x = load_ecg_dat()
# write_wfdb_file(ecg_frame,filename=record_path, write_dir=outputdir)


def load_challenge_data(filename):
    input_header_file = os.path.join(filename)
    with open(input_header_file, 'r') as f:
        header_data = f.readlines()
    return header_data


def import_key_data(path):
    gender = []
    age = []
    labels = []
    ecg_filenames = []
    for subdir, dirs, files in sorted(os.walk(path)):
        for filename in files:
            filepath = subdir + os.sep + filename
            if filepath.endswith(".hea"):
                header_data = load_challenge_data(filepath)
                labels.append(header_data[15][5:-1])
                ecg_filenames.append(filepath)
                gender.append(header_data[14][6:-1])
                age.append(header_data[13][6:-1])
    return gender, age, labels, ecg_filenames

def make_undefined_class(labels, df_unscored):
    df_labels = pd.DataFrame(labels)
    print(df_labels)
    for i in range(len(df_unscored.iloc[0:,1])):
        df_labels.replace(to_replace=str(df_unscored.iloc[i,1]), inplace=True ,value="undefined class", regex=True)
    return df_labels


def count_label_occurrences_with_df(csv_file_path):
    df = pd.DataFrame(labels)
    # 2. 提取第一列，处理空值（NaN）→ 替换为空字符串
    first_column = df.iloc[:, 0].fillna('')

    all_labels = (
        first_column.str.split(',')  # 按逗号分割
        .apply(lambda x: [s.strip() for s in x])  # 遍历每个编号去空格
        .explode()  # 展开列表为单行
        .dropna()  # 过滤NaN
        .loc[lambda x: x != '']  # 过滤空字符串
    )

    # 4. 统计次数并转字典
    # value_counts()：统计每个值的出现次数，返回Series（索引=编号，值=次数）
    # to_dict()：将Series转为字典
    label_count_dict = all_labels.value_counts().to_dict()
    print("编号出现次数统计（DataFrame版）：")
    for label, count in sorted(label_count_dict.items()):  # sorted按编号排序输出
        print(f"{label}: {count}次")

gender, age, labels, ecg_filenames = import_key_data("D:/study_notebook/DeepStudy_jupyter/data/Georgia/WFDB")
SNOMED_scored=pd.read_csv("D:/study_notebook/DeepStudy_jupyter/data/Georgia/SNOMED_mappings_scored.csv", sep=";")
SNOMED_unscored=pd.read_csv("D:/study_notebook/DeepStudy_jupyter/data/Georgia/SNOMED_mappings_unscored.csv", sep=";")
count_label_occurrences_with_df(labels)
df_labels = make_undefined_class(labels,SNOMED_unscored)


{"NORM":109,"AF":118,"IAVB":67,"LBBB":33,"RBBB":186,"PAC":57,"PVC":76,"STD":80,"STE":18}







