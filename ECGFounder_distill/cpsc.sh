#!/bin/bash

INPUT_BASE="/root/autodl-tmp/data/ptb/records500/"
OUTPUT_BASE="/root/autodl-tmp/data/ptb/records500_200ppi/"

# 构造完整的执行命令
cmd="python gen_ecg_images_from_data_batch.py \
     -i ${INPUT_BASE} \
     -o ${OUTPUT_BASE}"

# 执行目标命令
$cmd

# 循环结束提示
echo -e "\n🎉 所有指定路径的命令已执行完毕！"