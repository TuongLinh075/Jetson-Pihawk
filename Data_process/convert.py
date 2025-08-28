from ultralytics import YOLO

model = YOLO("/home/jetsonpro/Desktop/AI_detect/YoLo/models/yolov8n-face.pt")

model.export(format="engine", half=True, device=0, imgsz=640)

