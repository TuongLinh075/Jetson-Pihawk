import cv2

def FrameCapture(path):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total // 500, 1) 

    i = 0
    saved = 0
    while saved < 400:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(f"/home/jetsonpro/Desktop/AI_detect/YoLo/dataset/new_person/picture_{saved+1}.jpg", frame)
        saved += 1
        i += step
        print(f"Saved frame {saved} at position {i}")

    cap.release()

FrameCapture("/home/jetsonpro/Desktop/AI_detect/YoLo/models/new_person.mp4")
