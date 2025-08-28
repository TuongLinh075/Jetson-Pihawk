import os, sys, cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda, pycuda.autoinit
from numpy.linalg import norm
from ultralytics import YOLO

import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstRtspServer', '1.0')
from gi.repository import Gst, GstRtspServer, GLib

class FaceRecognizer:
    def __init__(self, rtsp_url, model, template, get_embedding, cosine, threshold):
        self.rtsp_url = rtsp_url
        self.model = model
        self.template = template
        self.get_embedding = get_embedding
        self.cosine = cosine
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

    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret or frame is None:
            print("Warning: Cannot read frame from camera")
            return None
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

class VideoStreamFactory(GstRtspServer.RTSPMediaFactory):
    def __init__(self, recognizer, **properties):
        super().__init__(**properties)
        self.recognizer = recognizer
        self.number_frames = 0
        self.fps = 20
        # width = 900  # self.recognizer.frame_width
        # height = 480
        self.width  = int(self.recognizer.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.recognizer.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.duration = 1 / self.fps * Gst.SECOND
        self.launch_string = (
            f'appsrc name=source is-live=true block=true format=GST_FORMAT_TIME '
            f'caps=video/x-raw,format=BGR,width={self.width},height={self.height},framerate=20/1 '
            '! videoconvert ! video/x-raw,format=I420 '
            '! x264enc speed-preset=ultrafast tune=zerolatency '
            '! rtph264pay config-interval=1 name=pay0 pt=96'
        )
    def on_need_data(self, src, length):
        frame = self.recognizer.process_frame()
        if frame is None:   
            return
        # frame = cv2.resize(frame, (900, 480))
        data = frame.tobytes()
        buf = Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        buf.duration = self.duration
        timestamp = self.number_frames * self.duration
        buf.pts = buf.dts = int(timestamp)
        buf.offset = timestamp
        self.number_frames += 1
        retval = src.emit('push-buffer', buf)
        if retval != Gst.FlowReturn.OK:
            print("Push buffer error:", retval)

    def do_create_element(self, url):
        return Gst.parse_launch(self.launch_string)

    def do_configure(self, rtsp_media):
        appsrc = rtsp_media.get_element().get_child_by_name('source')
        appsrc.connect('need-data', self.on_need_data)

class GstServer:
    def __init__(self, recognizer):
        self.server = GstRtspServer.RTSPServer()
        self.server.set_service("8554")
        factory = VideoStreamFactory(recognizer)
        factory.set_shared(True)
        self.server.get_mount_points().add_factory("/c20", factory)
        self.server.attach(None)
        print("RTSP stream ready at rtsp://192.168.144.100:8554/c20")

def cosine(a, b):
    return np.dot(a, b) / (norm(a) * norm(b) + 1e-8)

def get_embedding(face):
    img = cv2.resize(face, (112, 112))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[None, ...]
    img = np.ascontiguousarray(img, dtype=np.float32)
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

    model = YOLO(YOLO_ENGINE)

    recognizer = FaceRecognizer(
        rtsp_url="rtsp://192.168.144.108:554/main",
        model=model,
        template=template,
        get_embedding=get_embedding,
        cosine=cosine,
        threshold=0.45
    )

    Gst.init(None)
    server = GstServer(recognizer)
    loop = GLib.MainLoop()
    loop.run()