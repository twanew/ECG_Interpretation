#!/bin/bash

INPUT_BASE="/root/autodl-tmp/data/cpsc/CPSC_20_a/"
OUTPUT_BASE="/root/autodl-tmp/data/cpsc/CPSC_20_noise/"

# 构造完整的执行命令
cmd="python gen_ecg_images_from_data_batch.py \
     -i ${INPUT_BASE} \
     -o ${OUTPUT_BASE} \
      -s 210 -r 60 --augment -noise 30 --store_config"

# 执行目标命令
$cmd

# 循环结束提示
echo -e "\n🎉 所有指定路径的命令已执行完毕！"