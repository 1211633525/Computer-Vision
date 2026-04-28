from ultralytics import YOLO
import cv2
import hyperlpr3 as lpr3
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import time
import os

# ===================== 加载模型 =====================
vehicle_model = YOLO("yolov8s.pt")
catcher = lpr3.LicensePlateCatcher()

VEHICLE_MAP = {
    "car": "轿车",
    "truck": "货车",
    "bus": "公交车",
    "motorcycle": "摩托车"
}

def draw_chinese_text(img, text, position, font_size=20, color=(0, 0, 0)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("simhei.ttf", font_size)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def parse_plate(plate):
    text = plate[0]
    conf = plate[1]
    box = None

    if len(plate) == 4:
        box = plate[3]
    elif len(plate) == 3:
        val = plate[2]
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) == 4:
            box = val
        else:
            box = None

    return text, conf, box

# ===================== 主流程 =====================
print("==============================================")
print("        基于YOLOv8和HyperLPR3的车辆车牌识别系统")
print("==============================================\n")

start_time = time.time()

img_path = input("请输入图片路径：").strip().strip('"').strip("'")

# 图片检查
if not os.path.exists(img_path):
    print("错误：图片不存在，请检查路径！")
    exit()

img = cv2.imread(img_path)
if img is None:
    print("错误：无法读取图片（格式不支持）")
    exit()

results = vehicle_model(img, conf=0.4, verbose=False)
output_img = results[0].plot()

print("\n" + "="*50)
print("车辆 + 车牌 识别结果")
print("="*50)

vehicle_count = {}
plate_list = []
unique_plates = set()  # 车牌去重

for box in results[0].boxes:
    cls = vehicle_model.names[int(box.cls)]
    if cls not in VEHICLE_MAP:
        continue

    car_type = VEHICLE_MAP[cls]
    vehicle_count[car_type] = vehicle_count.get(car_type, 0) + 1

    x1, y1, x2, y2 = map(int, box.xyxy[0])
    h_img, w_img = img.shape[:2]
    cx1, cy1 = max(0, x1-5), max(0, y1-5)
    cx2, cy2 = min(w_img, x2+5), min(h_img, y2+5)
    car_img = img[cy1:cy2, cx1:cx2]

    plates = catcher(car_img)

    if plates:
        for plate in plates:
            text, conf, box_in_car = parse_plate(plate)
            print(f"{car_type} | 车牌：{text}（置信度：{conf:.2f}）")
            plate_list.append(text)
            unique_plates.add(text)

            if box_in_car is not None:
                px1 = cx1 + int(box_in_car[0])
                py1 = cy1 + int(box_in_car[1])
                px2 = cx1 + int(box_in_car[2])
                py2 = cy1 + int(box_in_car[3])
            else:
                px1, py1, px2, py2 = cx1, cy2 - 30, cx2, cy2

            cv2.rectangle(output_img, (px1, py1), (px2, py2), (0, 255, 0), 2)
            label = f"{text} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output_img, (px1, py1 - th - 8), (px1 + tw + 4, py1), (0, 255, 0), -1)
            output_img = draw_chinese_text(output_img, label, (px1 + 2, py1 - th - 6), font_size=18)
    else:
        print(f" {car_type} | 车牌：未识别")

# ===================== 统计输出 =====================
total_vehicle = sum(vehicle_count.values())
use_time = round(time.time() - start_time, 2)

print("\n车辆统计：")
for t, c in vehicle_count.items():
    print(f"   {t}：{c} 辆")
print(f"总计：{total_vehicle} 辆")

print(f"\n识别耗时：{use_time} 秒")

print("\n识别到的车牌（去重后）：")
for p in unique_plates:
    print(f"   {p}")

# 保存结果到TXT
result_txt = "识别结果记录.txt"
with open(result_txt, "w", encoding="utf-8") as f:
    f.write("=== 车辆车牌识别结果 ===\n")
    f.write(f"图片路径：{img_path}\n")
    f.write(f"识别时间：{time.ctime()}\n")
    f.write(f"耗时：{use_time} 秒\n\n")
    f.write("车辆统计：\n")
    for t, c in vehicle_count.items():
        f.write(f"  {t}：{c} 辆\n")
    f.write(f"\n总计车辆：{total_vehicle} 辆\n")
    f.write(f"\n识别到的车牌（去重）：\n")
    for p in unique_plates:
        f.write(f"  {p}\n")

print(f"\n识别记录已保存：{result_txt}")

cv2.imwrite("final_result.jpg", output_img)
print("\n结果已保存为 final_result.jpg")
print("全部识别完成！")