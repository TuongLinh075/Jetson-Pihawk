import cv2
import os
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop   

# ============ CONFIG ============
INPUT_DIR = "/home/jetsonpro/Desktop/AI_detect/YoLo/dataset/new_person"   
OUTPUT_DIR = "/home/jetsonpro/Desktop/AI_detect/YoLo/dataset/Label_5"
os.makedirs(OUTPUT_DIR, exist_ok=True)


app = FaceAnalysis(name="buffalo_l")   
app.prepare(ctx_id=0, det_size=(640, 640)) 

# ============ HÀM TIỀN XỬ LÝ ============
def preprocess_and_save(img_path, idx):
    img = cv2.imread(img_path)
    if img is None:
        print("Lỗi đọc ảnh:", img_path)
        return
    faces = app.get(img)
    if len(faces) > 0:
        face = faces[0]
        if hasattr(face, "kps") and face.kps is not None:
            aligned = norm_crop(img, face.kps)   
            save_path = os.path.join(OUTPUT_DIR, f"person1_{idx}.jpg")
            cv2.imwrite(save_path, aligned)
            print("Saved:", save_path)
        else:
            print(f"Warning: No keypoints for face at idx={idx}")
    else:
        print(f"Warning: No face detected at idx={idx}")

for idx, filename in enumerate(os.listdir(INPUT_DIR)):
    path = os.path.join(INPUT_DIR, filename)
    preprocess_and_save(path, idx)

print("Done! Tất cả ảnh đã được align và lưu tại", OUTPUT_DIR)