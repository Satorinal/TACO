#!/bin/bash

# 设置根目录
ROOT_DIR="/public/home/yuxi/taco/Marker_Removed_Allocentric_RGB_Videos"
OUTPUT_FILE="selected_triplets.txt"
MAX_ITERATIONS=100

# 清空输出文件
> $OUTPUT_FILE

# 获取所有 triplet 文件夹
triplets=("$ROOT_DIR"/*/)

# 记录已选择的 triplet
selected_triplets=()

# 处理 Ctrl+C
trap 'echo "终止脚本..."; kill $(jobs -p); exit' SIGINT

for ((i=0; i<MAX_ITERATIONS; i++)); do
    # 随机选择一个 triplet
    if [ ${#triplets[@]} -eq 0 ]; then
        echo "所有 triplet 已选择完毕，退出循环。"
        break
    fi

    random_index=$((RANDOM % ${#triplets[@]}))
    selected_triplet=${triplets[$random_index]}
    echo "$selected_triplet"

    # 获取 triplet 名称，确保完整性
    selected_triplet_name=$(basename "$selected_triplet")

    # 获取该 triplet 下的所有 sequence_name
    sequence_names=("$selected_triplet"*/)

    # 随机选择一个 sequence_name
    if [ ${#sequence_names[@]} -eq 0 ]; then
        echo "没有找到任何 sequence_name，跳过该 triplet。"
        continue
    fi

    random_seq_index=$((RANDOM % ${#sequence_names[@]}))
    selected_sequence_name=${sequence_names[$random_seq_index]}
    selected_sequence_name=$(basename "$selected_sequence_name")

    # 记录选择到的 triplet 和 sequence_name
    echo "$selected_triplet_name, $selected_sequence_name" >> "$OUTPUT_FILE"
    selected_triplets+=("$selected_triplet_name")

    # 激活每个 Python 脚本
    echo "运行 ts2.py ..."
    python ts2.py --triplet "$selected_triplet_name" --sequence_name "$selected_sequence_name"
    echo "运行 op.py ..."
    python op.py --triplet "$selected_triplet_name" --sequence_name "$selected_sequence_name"
    echo "运行 pred.py ..."
    python pred.py --triplet "$selected_triplet_name" --sequence_name "$selected_sequence_name"

    # 从 triplets 列表中移除已选择的 triplet
    triplets=("${triplets[@]:0:$random_index}" "${triplets[@]:$((random_index + 1))}")
done

echo "任务完成，总共选择了 ${#selected_triplets[@]} 个 triplet。"