# import cv2

# # RTSP GStreamer pipeline
# gst = (
#     "rtspsrc location=rtsp://192.168.144.108:554/main latency=100 ! "
#     "rtph264depay ! h264parse ! nvv4l2decoder ! "
#     "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
#     "video/x-raw, format=BGR ! appsink drop=1"
# )

# # Open RTSP stream
# cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)


# width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
# height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# fps = cap.get(cv2.CAP_PROP_FPS)
# if fps == 0:  
#     fps = 30

# print(f"Video size: {width}x{height}, FPS: {fps}")

# # VideoWriter to save file
# fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # or 'XVID', 'MJPG'
# out = cv2.VideoWriter("new.mp4", fourcc, fps, (width, height))

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Failed to read frame")
#         break
#     out.write(frame)
#     cv2.imshow("RTSP Camera", frame)

#     if cv2.waitKey(1) & 0xFF == 27:
#         break

# cap.release()
# out.release()
# cv2.destroyAllWindows()
import cv2

gst = (
    "rtspsrc location=rtsp://192.168.144.108:554/main latency=100 ! "
    "rtph264depay ! h264parse ! nvv4l2decoder ! "
    "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
    "video/x-raw, format=BGR ! appsink drop=1"
)

cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
if not cap.isOpened():
    print("Failed to open RTSP stream")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30

print(f"Video size: {width}x{height}, FPS: {fps}")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("new_person.mp4", fourcc, fps, (width, height))
if not out.isOpened():
    print("Failed to open VideoWriter")
    cap.release()
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break
    out.write(frame)
    cv2.imshow("RTSP Camera", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()