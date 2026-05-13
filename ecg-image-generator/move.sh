#!/bin/bash
# 脚本功能：从指定文件夹中提取所有.png文件并合并到目标文件夹
# 适用场景：Linux系统，需确保有目标文件夹的读写权限

# ======================== 配置区（可根据需要修改）========================
# 定义源文件夹列表（已去除重复的路径，避免重复处理）
SOURCE_DIRS=(
    "/root/autodl-tmp/data/cpsc/CPSC_40_wa_60ppi"
    "/root/autodl-tmp/data/cpsc/CPSC_20_w_60ppi"
    "/root/autodl-tmp/data/cpsc/CPSC_20_a_60ppi"
    "/root/autodl-tmp/data/cpsc/CPSC_20_60ppi"
)

# 定义目标文件夹（所有png文件最终合并到这里）
TARGET_DIR="/root/autodl-tmp/data/cpsc/cpsc100_60ppi"

# ======================== 执行区 ========================
# 1. 创建目标文件夹（-p确保父目录不存在时自动创建，已存在则不报错）
echo "第一步：创建目标文件夹 ${TARGET_DIR}..."
mkdir -p "${TARGET_DIR}"
if [ $? -ne 0 ]; then
    echo "错误：创建目标文件夹失败，请检查路径权限！"
    exit 1
fi

# 2. 查找并复制所有.png文件（-n避免覆盖同名文件）
echo -e "\n第二步：开始提取并复制.png文件..."
find "${SOURCE_DIRS[@]}" -type f -name "*.png" -exec cp -n {} "${TARGET_DIR}/" \;

# 检查复制命令是否执行成功
if [ $? -eq 0 ]; then
    echo "✅ .png文件复制完成！"
else
    echo "❌ 复制过程中出现错误，请检查源文件夹路径是否正确！"
    exit 1
fi

# 3. 验证结果（统计文件数量，输出提示）
echo -e "\n第三步：验证提取结果..."
PNG_COUNT=$(find "${TARGET_DIR}" -type f -name "*.png" | wc -l)
echo "📊 目标文件夹 ${TARGET_DIR} 中共有 ${PNG_COUNT} 个.png文件"
echo -e "\n🎉 所有操作执行完成！"

exit 0