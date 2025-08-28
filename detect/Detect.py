import os, sys, cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda, pycuda.autoinit
from numpy.linalg import norm
from ultralytics import YOLO


# ================== TensorRT Embedding Extractor ==================
class TRTInference:
    def __init__(self, engine_path: str, input_shape=(1, 3, 112, 112)):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.inp, self.out = None, None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inp = name
            else:
                self.out = name

        # Set shape
        self.context.set_input_shape(self.inp, input_shape)
        self.inp_shape = self.context.get_tensor_shape(self.inp)
        self.out_shape = self.context.get_tensor_shape(self.out)

        # dtype
        self.inp_dtype, self.out_dtype = np.float32, np.float32

        # Allocate GPU memory
        self.d_in = cuda.mem_alloc(int(np.prod(self.inp_shape)) * np.dtype(self.inp_dtype).itemsize)
        self.d_out = cuda.mem_alloc(int(np.prod(self.out_shape)) * np.dtype(self.out_dtype).itemsize)

        self.context.set_tensor_address(self.inp, int(self.d_in))
        self.context.set_tensor_address(self.out, int(self.d_out))

    def preprocess(self, face):
        img = cv2.resize(face, (112, 112))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[None, ...]  # (1,3,112,112)
        return np.ascontiguousarray(img, dtype=np.float32)

    def get_embedding(self, face):
        img = self.preprocess(face)
        cuda.memcpy_htod(self.d_in, img)
        self.context.execute_v2(bindings=[int(self.d_in), int(self.d_out)])
        out_np = np.empty(self.out_shape, dtype=self.out_dtype)
        cuda.memcpy_dtoh(out_np, self.d_out)
        return out_np.reshape(-1)


# ================== Face Recognizer ==================
class FaceRecognizer:
    def __init__(self, rtsp_url, yolo_engine_path, template_path, trt_inference, threshold=0.4):
        self.rtsp_url = rtsp_url
        self.model = YOLO(yolo_engine_path)
        self.template = np.load(template_path).astype(np.float32).reshape(-1)
        self.trt = trt_inference
        self.threshold = threshold
        self.cap = self._open_rtsp_stream()

    def _open_rtsp_stream(self):
        gst = (
            f"rtspsrc location={self.rtsp_url} latency=100 ! "
            "rtph264depay ! h264parse ! nvv4l2decoder ! "
            "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
            "video/x-raw, format=BGR ! appsink drop=1"
        )
        return cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)

    def _cosine(self, a, b):
        return np.dot(a, b) / (norm(a) * norm(b) + 1e-8)

    def _process_frame(self, frame):
        results = self.model(frame, verbose=False)
        for r in results:
            for (x1, y1, x2, y2) in r.boxes.xyxy.cpu().numpy().astype(int):
                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                sim = self._cosine(self.trt.get_embedding(face), self.template)
                if sim > self.threshold:
                    color, label = (0, 255, 0), f"HI-Linh ({sim:.2f})"
                    print(f"Hi Linh")
                else:
                    color, label = (0, 0, 255), f"Who-are-you ({sim:.2f})"
                    print(f"Unknown")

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
            if cv2.waitKey(1) & 0xFF == 27:  
                break
        self.cap.release()
        cv2.destroyAllWindows()
        

if __name__ == "__main__":
    TEMPLATE_PATH = "person5_template.npy"
    ENGINE_PATH   = "w600k_r50.engine"
    YOLO_ENGINE   = "/home/jetsonpro/Desktop/AI_detect/YoLo/models/yolov8n-face.engine"

    trt_infer = TRTInference(ENGINE_PATH)
    recognizer = FaceRecognizer(
        rtsp_url="rtsp://192.168.144.108:554/main",
        yolo_engine_path=YOLO_ENGINE,
        template_path=TEMPLATE_PATH,
        trt_inference=trt_infer,
        threshold=0.40
    )
    recognizer.run()
