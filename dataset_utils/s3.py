import numpy as np

# 替换为你的 .npy 文件路径
file_path = "/public/home/yuxi/TACO/dataset_utils/ren/xyz/(skim off, bowl, bowl)/20231013_142/22139905_coords.npy"

# 加载 .npy 文件
data = np.load(file_path)

# 打印数组的形状
print(f"Shape of the array: {data.shape}")

# 可选：打印数组的部分内容以检查数据
print(f"First few elements:\n{data[:5]}")