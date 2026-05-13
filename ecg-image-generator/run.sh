#!/bin/bash

# 定义基础路径前缀
INPUT_BASE="/root/autodl-tmp/data/ptb/records100/"
OUTPUT_BASE="/root/autodl-tmp/data/ptb/records500_2/"

# 循环生成 0, 1000, 2000 ... 21000 的数字（步长1000）
for num in $(seq 12000 1000 21000); do
    # 将数字格式化为5位字符串（自动补零）
    num_str=$(printf "%05d" $num)

    # 构造完整的执行命令
    cmd="python gen_ecg_images_from_data_batch.py \
         -i ${INPUT_BASE}${num_str} \
         -o ${OUTPUT_BASE}${num_str} \
         --num_columns=3 -r 75"

    # 打印当前执行的命令（便于排查）
    echo -e "\n======================================"
    echo "正在处理: ${num_str}"
    echo "======================================"

    # 执行目标命令
    $cmd
    # 捕获命令执行状态，打印结果
    if [ $? -eq 0 ]; then
        echo "✅ 成功执行: ${num_str}"
    else
        echo "❌ 执行失败: ${num_str}" >&2
    fi
done

# 循环结束提示
echo -e "\n🎉 所有指定路径的命令已执行完毕！"