import os
import cv2
import numpy as np
from ultralytics import YOLO

# 模型
model = YOLO(
    r"D:\Program_Files\ultralytics-8.3.182\runs\segment\train2\weights\best.pt"
)

# 输入文件夹
input_dir = r"D:\Program_Files\ultralytics-8.3.182\datasets\fire\L-120144"

# 输出文件夹
output_dir = r"D:\Program_Files\ultralytics-8.3.182\datasets\fire\result1"

os.makedirs(output_dir, exist_ok=True)

# 支持的图片格式
img_ext = ('.jpg', '.jpeg', '.png', '.bmp')

for img_name in os.listdir(input_dir):

    if not img_name.lower().endswith(img_ext):
        continue

    img_path = os.path.join(input_dir, img_name)

    print(f"处理: {img_name}")

    img = cv2.imread(img_path)

    results = model(img_path)

    for r in results:

        if r.masks is None:
            continue

        fire_count = 0

        for i, mask in enumerate(r.masks.data):

            cls = int(r.boxes.cls[i])

            # 只保留火焰
            if model.names[cls] != "flame":
                continue

            mask = mask.cpu().numpy()

            mask = cv2.resize(
                mask,
                (img.shape[1], img.shape[0])
            )

            mask = (mask > 0.5).astype(np.uint8)

            rgba = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2BGRA
            )

            rgba[:, :, 3] = mask * 255

            save_name = os.path.splitext(img_name)[0] + ".png"

            save_path = os.path.join(
                output_dir,
                save_name
            )

            cv2.imwrite(save_path, rgba)

            fire_count += 1

    print(f"完成: {img_name}")

print("全部处理完成")