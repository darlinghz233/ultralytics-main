from ultralytics import YOLO
import os
# 加载模型
model = YOLO("runs/detect/train4/weights/best.pt")  # 加载预训练模型（建议用于训练）
os.makedirs("/home/io-d/yolov8/ultralytics-main/result", exist_ok=True)
# 使用模型
metrics = model.val(data="/home/io-d/yolov8/ultralytics-main/dataset/data/data.yaml")  # 在验证集上评估模型性能
print(metrics)

# results = model.predict(
#     source="runs/detect/train4/input_video.mp4",  # 输入视频路径
#     save=True,                                   # 自动保存带检测框的视频
#     save_txt=True,                               # 可选：保存检测结果的txt标签
#     save_conf=True,                              # 可选：在标签中保存置信度
#     project="/home/io-d/yolov8/ultralytics-main/result",  # 输出目录
#     name="video_results",                        # 输出子目录名称
#     exist_ok=True                                # 允许覆盖已有结果
# )
# print(f"视频结果已保存到: /home/io-d/yolov8/ultralytics-main/result/video_results/")
