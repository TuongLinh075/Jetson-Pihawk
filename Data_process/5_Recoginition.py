import os, sys, cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda, pycuda.autoinit
from numpy.linalg import norm
from ultralytics import YOLO

# ================= CONFIG =================
TEMPLATE_PATH = "person4_template.npy"
ENGINE_PATH   = "w600k_r50.engine"
YOLO_ENGINE   = "/home/jetsonpro/Desktop/AI_detect/YoLo/models/yolov8n-face.engine"
THRESHOLD     = 0.6

# ================= LOAD TEMPLATE =================
template = np.load(TEMPLATE_PATH).astype(np.float32).reshape(-1)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
with open(ENGINE_PATH, "rb") as f, trt.Runtime(TRT_LOGGER) as rt:
    engine = rt.deserialize_cuda_engine(f.read())
context = engine.create_execution_context()
stream  = cuda.Stream()

inp, out = None, None
for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
        inp = name
    else:
        out = name

context.set_input_shape(inp, (1,3,112,112))
inp_shape  = context.get_tensor_shape(inp)
out_shape  = context.get_tensor_shape(out)
inp_dtype  = np.float32
out_dtype  = np.float32

d_in  = cuda.mem_alloc(int(np.prod(inp_shape)) * np.dtype(inp_dtype).itemsize)
d_out = cuda.mem_alloc(int(np.prod(out_shape)) * np.dtype(out_dtype).itemsize)

context.set_tensor_address(inp, int(d_in))
context.set_tensor_address(out, int(d_out))

# ================= FUNCTIONS =================
def preprocess(img):
    img = cv2.resize(img, (112,112))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = img/127.5 - 1.0
    return np.ascontiguousarray(img.transpose(2,0,1)[None], dtype=np.float32)

def get_embedding(face):
    host_in = preprocess(face)
    cuda.memcpy_htod_async(d_in, host_in, stream)
    context.execute_async_v3(stream.handle)
    host_out = np.empty(out_shape, dtype=out_dtype)
    cuda.memcpy_dtoh_async(host_out, d_out, stream)
    stream.synchronize()
    emb = host_out.reshape(-1).astype(np.float32)
    return emb / (norm(emb) + 1e-8)

def cosine(a,b): return float(np.dot(a,b)/(norm(a)*norm(b)+1e-8))

model = YOLO(YOLO_ENGINE, task="detect")

def main():
    gst = ("rtspsrc location=rtsp://192.168.144.108:554/main latency=100 ! "
           "rtph264depay ! h264parse ! nvv4l2decoder ! "
           "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
           "video/x-raw, format=BGR ! appsink drop=1")
    cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("not open camera ")
            break
        results = model(frame, verbose=False)
        for r in results:
            for (x1,y1,x2,y2) in r.boxes.xyxy.cpu().numpy().astype(int):
                face = frame[y1:y2, x1:x2]
                if face.size == 0: 
                    continue
                sim = cosine(get_embedding(face), template)
                color = (0,255,0) if sim>THRESHOLD else (0,0,255)
                label = f"{'LinhPro' if sim>THRESHOLD else 'Unknown'} ({sim:.2f})"
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                cv2.putText(frame,label,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
        cv2.imshow("Face GPU", frame)
        if cv2.waitKey(1)&0xFF==27: break
    cap.release(); cv2.destroyAllWindows()

if __name__=="__main__": main()
