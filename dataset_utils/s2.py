import pickle
import torch
# 指定文件路径
file_path = "/public/home/yuxi/TACO/dataset_utils/2dpt/(pour in some, teapot, kettle)/20231019_051/22070938_2d_joints.pkl"

# 打开并读取 pkl 文件
with open(file_path, 'rb') as file:
    data = pickle.load(file)

# 检查字典中的键及其形状
right_hand_2d_coords = data.get('right_hand_2d', None)
left_hand_2d_coords = data.get('left_hand_2d', None)

# 打印形状
if right_hand_2d_coords is not None:
    print(f"'right_hand_2d' shape: {right_hand_2d_coords.shape}")
    print(f"'right_hand_2d' 1 frame: {right_hand_2d_coords[0]}")
    print(f"'right_hand_2d' 2 frame: {right_hand_2d_coords[1]}")
    print(f"'right_hand_2d' 2 frame: {right_hand_2d_coords[2]}")
    print(f"'right_hand_2d' 2 frame: {right_hand_2d_coords[3]}")
    print(f"'right_hand_2d' 2 frame: {right_hand_2d_coords[4]}")
else:
    print("'right_hand_2d' not found in the dictionary.")

if left_hand_2d_coords is not None:
    print(f"'left_hand_2d' shape: {left_hand_2d_coords.shape}")
else:
    print("'left_hand_2d' not found in the dictionary.")



# 指定文件路径
file_path = "/public/home/yuxi/taco/processed2/(brush, brush, bowl)/20230919_036/22070938.tensors.pth"

# 加载 .pth 文件，映射到 CPU
data = torch.load(file_path, map_location='cpu')

# 检查字典中的每个键及其形状
for key, value in data.items():
    print(f"Key: {key}, Value Shape: {value.shape if hasattr(value, 'shape') else 'Not a tensor'}")