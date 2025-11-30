import cv2

def center_crop(frame, target_shape):
    """中心裁剪函数"""
    h, w, _ = frame.shape
    target_h, target_w = target_shape

    # 计算中心裁剪的起始位置
    start_x = (w - target_w) // 2
    start_y = (h - target_h) // 2

    # 裁剪并返回
    return frame[start_y:start_y + target_h, start_x:start_x + target_w]

def process_video(video_path, target_shape):
    """处理视频并获取中心裁剪的第一帧"""
    # 使用cv2读取视频
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: Could not open video.")
        return None

    # 读取第一帧
    ret, frame = cap.read()
    cap.release()  # 释放视频捕获对象

    if not ret:
        print("Error: Could not read frame.")
        return None

    # 进行中心裁剪
    cropped_frame = center_crop(frame, target_shape)

    return cropped_frame



# 使用示例
video_path = '/public/home/yuxi/TACO/dataset_utils/out2/(pour in some, teapot, kettle)/20231031_110/22070938.mp4'
target_shape = (480, 832)  # 目标裁剪尺寸（高度, 宽度）

cropped_image = process_video(video_path, target_shape)


# 如果需要保存裁剪后的图像
cv2.imwrite('cropped_frame.png', cropped_image)