import os

def count_coord_mp4_files(directory):
    count = 0
    # 遍历目录及其所有子目录
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('_small_xyz.tensors.pth'):
                count += 1
    return count

# 指定要检查的目录
directory_path = '/public/home/yuxi/taco/processed2' #'/public/home/yuxi/TACO/dataset_utils/ren/xyz'
coords_mp4_count = count_coord_mp4_files(directory_path)

print(coords_mp4_count)