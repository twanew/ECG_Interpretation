import ast

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from dataPro.ptb_process import select_dataset


def get_label(Y):
    # 将'scp_codes' 列中的每个字符串形式的字典转换为实际的字典对象
    Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))

    agg_df = pd.read_csv("D:/study_notebook/DeepStudy_jupyter/data/raw/scp_statements.csv", index_col=0)
    # 筛选出 'diagnostic' 列为 1 的行，可能是只保留诊断相关的数据
    agg_df = agg_df

    def agg(y_dic):
        temp = []

        for key in y_dic.keys():
            if key in agg_df.index:
                temp.append(key)
        return list(set(temp))
    #按照Y的scp_codes的概率计算出属于五大类中的哪些类
    Y["diagnostic_superclass"] = Y.scp_codes.apply(agg)
    #计算这个患者是属于多少个类
    Y["superdiagnostic_len"] = Y["diagnostic_superclass"].apply(lambda x: len(x))
    #统计每种类别一共出现多少次
    counts = pd.Series(np.concatenate(Y.diagnostic_superclass.values)).value_counts()
    result_dict = counts.to_dict()
    # 过滤无效或低频类别（当前代码）
    Y["diagnostic_superclass"] = Y["diagnostic_superclass"].apply(
        lambda x: list(set(x).intersection(set(counts.index.values)))
    )
    #Y的维度：DataFrame(21430, 29)
    Y = Y[Y["superdiagnostic_len"] >= 1]
    mlb = MultiLabelBinarizer()
    mlb.fit(Y["diagnostic_superclass"])

    label = mlb.transform(Y["diagnostic_superclass"].values)
    # 将numpy数组转为列表（方便CSV存储）
    Y["rhythm_label"] = [row.tolist() for row in label]
    df = Y[["ecg_id", "age", "sex", "strat_fold", "filename_lr", "filename_hr", "rhythm_label"]]
    df.to_csv("../../data/raw/ptb_rhythm_class11.csv", index=False, encoding="utf-8")
    return label

# df_label_path = '../../data/raw/ptbxl_database.csv'
# df_label = pd.read_csv(df_label_path)
# train_df, val_df, test_df = select_dataset(df_label)
# labels = get_label(test_df)
# print("ok")

def reorder_dict_by_key_list(original_dict, key_list):
    """
    根据指定的key列表顺序调整字典顺序
    :param original_dict: 原始字典
    :param key_list: 指定顺序的key列表
    :return: 调整后的新字典
    """
    reordered_dict = {}
    for key in key_list:
        if key in original_dict:
            reordered_dict[key] = original_dict[key]
    return reordered_dict

target_key_order = ['1AVB', '2AVB', '3AVB', 'ALMI', 'AMI', 'ANEUR','ASMI' ,'CLBBB' ,'CRBBB', 'DIG', 'EL', 'ILBBB', 'ILMI', 'IMI', 'INJAL' ,'INJAS' ,'INJIL', 'INJIN', 'INJLA' ,'IPLMI', 'IPMI' ,'IRBBB' ,'ISCAL', 'ISCAN' ,'ISCAS', 'ISCIL', 'ISCIN', 'ISCLA' ,'ISC_', 'IVCD' ,'LAFB', 'LAO/LAE', 'LMI' ,'LNGQT' ,'LPFB', 'LVH', 'NDT', 'NORM' ,'NST_', 'PMI' ,'RAO/RAE', 'RVH', 'SEHYP' ,'WPW']
original_dict = {'NORM': 964, 'IMI': 268, 'ASMI': 236, 'LVH': 214, 'NDT': 183, 'LAFB': 163, 'ISC_': 128, 'IRBBB': 112, '1AVB': 80, 'IVCD': 79, 'NST_': 77, 'ISCAL': 66, 'CLBBB': 54, 'CRBBB': 54, 'ILMI': 48, 'LAO/LAE': 42, 'AMI': 35, 'ALMI': 29, 'ISCIN': 22, 'INJAS': 22, 'LMI': 20, 'ISCIL': 18, 'LPFB': 18, 'DIG': 18, 'ISCAS': 17, 'ISCLA': 14, 'INJAL': 14, 'RVH': 12, 'LNGQT': 11, 'RAO/RAE': 10, 'ANEUR': 10, 'EL': 9, 'ILBBB': 8, 'WPW': 8, 'IPLMI': 5, 'ISCAN': 4, 'SEHYP': 3, 'IPMI': 3, 'INJLA': 2, 'PMI': 2, '3AVB': 2, 'INJIN': 2, 'INJIL': 2, '2AVB': 1}

result_dict = reorder_dict_by_key_list(original_dict, target_key_order)
print(result_dict)
