import os
import subprocess
import argparse

def list_triplet_sequence_combinations(base_path):
    combinations = []
    
    for triplet in os.listdir(base_path):
        triplet_path = os.path.join(base_path, triplet)
        if os.path.isdir(triplet_path):
            for sequence_name in os.listdir(triplet_path):
                sequence_path = os.path.join(triplet_path, sequence_name)
                if os.path.isdir(sequence_path):
                    combinations.append((triplet, sequence_name))
    
    return combinations

def main(base_directory, part, seg):
    combinations = list_triplet_sequence_combinations(base_directory)
    print(f"总共有 {len(combinations)} 个 scene")

    #combinations = [("(skim off, bowl, bowl)", "20231013_132"), ("(skim off, bowl, bowl)","20231013_117"), ("(skim off, bowl, bowl)","20231013_157"), ("(skim off, bowl, bowl)","20230927_020"), ("(skim off, bowl, bowl)", "20231013_142")]

    # 计算每一部分的长度
    total_combinations = len(combinations)
    part_length = total_combinations // seg

    # 计算当前部分的起始和结束索引
    start_index = part * part_length
    end_index = start_index + part_length if part < seg - 1 else total_combinations

    # 执行命令
    print(f"我们只要执行 {len(combinations[start_index:end_index])} 个")
    
    # 计数器
    executed_count = 0

    for i in range(start_index, end_index):
        triplet, sequence_name = combinations[i]
        command = f"python xyz.py --triplet \"{triplet}\" --sequence \"{sequence_name}\""
        print(f"Executing: {command}")
        
        # 使用 subprocess.run 执行命令，等待完成
        result = subprocess.run(command, shell=True)

        # 检查命令是否成功执行
        if result.returncode == 0:
            executed_count += 1  # 成功执行，增加计数
            print(f"Successfully executed for triplet: {triplet}, sequence: {sequence_name}")
            print(f"当前成功执行的序列数量: {executed_count}")  # 立即打印成功数量
        else:
            print(f"Error executing for triplet: {triplet}, sequence: {sequence_name}")

    print(f"总共成功执行了 {executed_count} 条 sequence")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process some triplet sequences.')
    parser.add_argument('--base_directory', type=str, default="/public/home/yuxi/taco/Marker_Removed_Allocentric_RGB_Videos", help='The base directory containing triplet sequences.')
    parser.add_argument('--part', type=int, required=True, help='The part of the segment to execute (0 to seg-1).')
    parser.add_argument('--seg', type=int, default=8, help='The number of segments to divide the combinations into (default is 4).')

    args = parser.parse_args()

    main(args.base_directory, args.part, args.seg)