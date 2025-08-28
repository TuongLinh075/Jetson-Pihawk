from ultralytics import YOLO
import cv2
import time

model = YOLO("/home/jetsonpro/Desktop/AI_detect/YoLo/models/yolov8n-face.engine")

gst = (
    "rtspsrc location=rtsp://192.168.144.108:554/main latency=100 ! "
    "rtph264depay ! h264parse ! nvv4l2decoder ! "
    "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
    "video/x-raw, format=BGR ! appsink drop=1"
)

cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
prev = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect face
    results = model(frame, device=0)  # device=0 = GPU

    annotated_frame = results[0].plot()

    cv2.imshow("YOLOv8-Face TensorRT", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()