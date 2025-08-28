import os, sys, cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda, pycuda.autoinit
from numpy.linalg import norm
from ultralytics import YOLO

class FaceRecognizer:
    def __init__(self, rtsp_url, model, template, get_embedding, cosine, threshold):
        self.rtsp_url = rtsp_url
        self.model = model
        self.template = template
        self.get_embedding = get_embedding
        self.cosine = cosine
        self.threshold = threshold
        self.window_name = "Face Recognition GPU"
        self.cap = self._open_rtsp_stream()

    def _open_rtsp_stream(self):
        gst = (
            f"rtspsrc location={self.rtsp_url} latency=100 ! "
            "rtph264depay ! h264parse ! nvv4l2decoder ! "
            "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
            "video/x-raw, format=BGR ! appsink drop=1"
        )
        return cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)

    def _process_frame(self, frame):
        results = self.model(frame, verbose=False)
        for r in results:
            for (x1, y1, x2, y2) in r.boxes.xyxy.cpu().numpy().astype(int):
                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                sim = self.cosine(self.get_embedding(face), self.template)
                if sim > self.threshold:
                    color = (0, 255, 0)
                    label = f"HI-Linh ({sim:.2f})"
                else:
                    color = (0, 0, 255)
                    label = f"Who-are-you ({sim:.2f})"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def run(self):
        if not self.cap.isOpened():
            print("Không mở được camera RTSP")
            return
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Không đọc được frame từ camera")
                break
            frame = self._process_frame(frame)
            # cv2.imshow(self.window_name, frame)
            print("Frame processed, ready to display")
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
        self.cap.release()
        cv2.destroyAllWindows()


def cosine(a, b):
    return np.dot(a, b) / (norm(a) * norm(b) + 1e-8)

def get_embedding(face):
    # Preprocess face to 112x112, BGR->RGB, normalize to [0,1], NCHW
    img = cv2.resize(face, (112, 112))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[None, ...]  # (1,3,112,112)
    img = np.ascontiguousarray(img, dtype=np.float32)
    # Copy to device
    cuda.memcpy_htod(d_in, img)
    context.execute_v2(bindings=[int(d_in), int(d_out)])
    out_np = np.empty(out_shape, dtype=out_dtype)
    cuda.memcpy_dtoh(out_np, d_out)
    return out_np.reshape(-1)

if __name__ == "__main__":
    TEMPLATE_PATH = "person5_template.npy"
    ENGINE_PATH   = "w600k_r50.engine"
    YOLO_ENGINE   = "/home/jetsonpro/Desktop/AI_detect/YoLo/models/yolov8n-face.engine"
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

    # Load YOLO model
    model = YOLO(YOLO_ENGINE)

    recognizer = FaceRecognizer(
        rtsp_url="rtsp://192.168.144.108:554/main",
        model=model,
        template=template,
        get_embedding=get_embedding,
        cosine=cosine,
        threshold=0.40
    )
    recognizer.run()