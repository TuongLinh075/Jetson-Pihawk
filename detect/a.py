#!/usr/bin/env python3
import os
import sys
from time import sleep
import time
import cv2
import numpy as np
from numpy.linalg import norm
from ultralytics import YOLO


# DeepSORT imports (repo: https://github.com/nwojke/deep_sort)
from deep_sort import Detection
from deep_sort import Tracker
from deep_sort import NearestNeighborDistanceMetric

# TensorRT Embedding 
import tensorrt as trt
import pycuda.driver as cuda, pycuda.autoinit

#TCP/IP
import socket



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


        self.context.set_input_shape(self.inp, input_shape)
        self.inp_shape = self.context.get_tensor_shape(self.inp)
        self.out_shape = self.context.get_tensor_shape(self.out)

        self.inp_dtype, self.out_dtype = np.float32, np.float32

        # Allocate GPU memory
        self.d_in = cuda.mem_alloc(int(np.prod(self.inp_shape)) * np.dtype(self.inp_dtype).itemsize)
        self.d_out = cuda.mem_alloc(int(np.prod(self.out_shape)) * np.dtype(self.out_dtype).itemsize)

        self.context.set_tensor_address(self.inp, int(self.d_in))
        self.context.set_tensor_address(self.out, int(self.d_out))

    # def preprocess(self, face):
    #     img = cv2.resize(face, (112, 112))
    #     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    #     img = img.astype(np.float32) / 255.0
    #     img = np.transpose(img, (2, 0, 1))[None, ...]  # (1,3,112,112)
    #     return np.ascontiguousarray(img, dtype=np.float32)
    def preprocess(self, face):
        img = cv2.resize(face, (112, 112))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        img = (img - 127.5) / 128.0
        img = np.transpose(img, (2, 0, 1))[None, ...]  # (1,3,112,112)
        return np.ascontiguousarray(img, dtype=np.float32)

    def get_embedding(self, face):
        img = self.preprocess(face)
        cuda.memcpy_htod(self.d_in, img)
        self.context.execute_v2(bindings=[int(self.d_in), int(self.d_out)])
        out_np = np.empty(self.out_shape, dtype=self.out_dtype)
        cuda.memcpy_dtoh(out_np, self.d_out)
        return out_np.reshape(-1)

############### SETUP GIMBAL ####################
class C20Base:
    def __init__(self, ip = "192.168.144.108", port = 5000):
        self.ip = ip 
        self.port = port

    def send_cmd(self, cmd: str):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.connect((self.ip, self.port))
            sock.sendall(cmd.encode("ascii"))
            # print(f"[Sent] {cmd}") 

class C20Gimbal(C20Base):

    def _clamp_angle(self, axis_flag, angle_deg):
        if axis_flag == "GAY":  # Yaw
            return max(-90, min(90, angle_deg))
        elif axis_flag == "GAP":  # Pitch
            return max(-90, min(90, angle_deg))
        return angle_deg


    def move_angle(self, axis_flag, angle_deg, speed_dps):
        if axis_flag not in ["GAY", "GAP", "GAM"]:
            print("axis_flag phải là một trong: GAY, GAP, GAM")
            return

        angle_deg = self._clamp_angle(axis_flag, angle_deg)

        angle_val = int(angle_deg * 100)

        if angle_val < 0:
            angle_val = (1 << 16) + angle_val
        angle_hex = f"{angle_val:04X}"

        speed_val = int(speed_dps * 10)
        speed_val = max(0, min(99, speed_val))
        speed_hex = f"{speed_val:02X}"

        cmd_no_crc = f"#TPUG6w{axis_flag}{angle_hex}{speed_hex}"
        cmd = cmd_no_crc + self._crc(cmd_no_crc)
        self.send_cmd(cmd)

    def _crc(self, cmd_str_no_crc):
        total = sum(cmd_str_no_crc.encode("ascii"))
        crc_val = total & 0xFF   
        return f"{crc_val:02X}"

#################### GIMBAL CONTROL

class GimbalController(C20Gimbal):
    def __init__(self, W=1920, H=1080, HFOV=78, VFOV=45, speed=10):
        super().__init__()
        self.W = W
        self.H = H
        self.cx = W // 2
        self.cy = H // 2
        self.HFOV = HFOV
        self.VFOV = VFOV

        self.yaw_offset = 0.0     
        self.pitch_offset = 0.0

        self.speed = speed

        self.prev_yaw_err = 0
        self.prev_pitch_err = 0
        self.last_send =0
        # buffer smooth
        self.smooth_x = self.cx
        self.smooth_y = self.cy


    def compute_command(self, x_center, y_center, kx=0.01, ky=0.01, kd=0.001, 
                        alpha=0.85, dead_pixel=15, max_angle=90):

        self.smooth_x = alpha * self.smooth_x + (1 - alpha) * x_center
        self.smooth_y = alpha * self.smooth_y + (1 - alpha) * y_center

        dx_pix = self.smooth_x - self.cx
        dy_pix = self.smooth_y - self.cy

        if abs(dx_pix) < dead_pixel:
            dx_pix = 0
        if abs(dy_pix) < dead_pixel:
            dy_pix = 0

        yaw_err   = dx_pix * (self.HFOV / self.W)
        pitch_err = dy_pix * (self.VFOV / self.H)

        yaw_cmd   = kx * yaw_err + kd * (yaw_err - self.prev_yaw_err)
        pitch_cmd = ky * pitch_err + kd * (pitch_err - self.prev_pitch_err)

        self.prev_yaw_err = yaw_err
        self.prev_pitch_err = pitch_err

        yaw_target   = self.yaw_offset   + yaw_cmd
        pitch_target = self.pitch_offset + pitch_cmd

        yaw_target   = max(-max_angle, min(max_angle, yaw_target))
        pitch_target = max(-max_angle, min(max_angle, pitch_target))

        self.yaw_offset   = yaw_target
        self.pitch_offset = pitch_target

        return yaw_target, pitch_target
 
                          
    def send_command(self,yaw,pitch):

        print(f"Send Gimbal : {yaw:.2f}, pitch: {pitch:.2f}, speed: {self.speed}")
        self.move_angle("GAY", yaw,   self.speed)
        sleep(0.01)
        self.move_angle("GAP", pitch, self.speed)
        sleep(0.01)
        print("-------------------------END ID-----------------------")

# ================== Face Recognizer + DeepSORT integration ==================
class FaceDeepSort:
    def __init__(self, rtsp_url, yolo_engine_path, trt_engine_path, template_path,
                 max_cosine_distance=0.5, nn_budget=100, recognition_threshold=0.40,
                 run_display=True):

        self.rtsp_url = rtsp_url
        self.model = YOLO(yolo_engine_path)

        self.template = np.load(template_path).astype(np.float32).reshape(-1)
        self.template = self.template / (norm(self.template) + 1e-8)

        self.trt = TRTInference(trt_engine_path)

        metric = NearestNeighborDistanceMetric("cosine", max_cosine_distance, nn_budget)
        self.tracker = Tracker(metric, max_iou_distance=0.7, max_age=60, n_init=2)

        self.recognition_threshold = recognition_threshold
        self.cap = self._open_rtsp_stream()
        self.display = run_display

        # id label
        self.id_to_label = {}
        self.last_send_time = 0

        self.gimbal = None
        
    # landmark alignment of ArcFace
    # ARC_SRC = np.array([
    #     [38.2946, 51.6963],
    #     [73.5318, 51.5014],
    #     [56.0252, 71.7366],
    #     [41.5493, 92.3655],
    #     [70.7299, 92.2041]
    # ], dtype=np.float32)


    # @staticmethod
    # def align_face(img, landmarks, image_size=(112, 112)):
    #     """
    #     Align face to ArcFace standard position.
    #     landmarks: np.ndarray shape (5,2) 
    #             (left_eye, right_eye, nose, left_mouth, right_mouth)
    #     """
    #     src = FaceDeepSort.ARC_SRC
    #     dst = landmarks.astype(np.float32)

    #     M, _ = cv2.estimateAffinePartial2D(dst, src, method=cv2.LMEDS)

    #     if M is None:
    #         # fallback: resize bounding box thay vì align
    #         return cv2.resize(img, image_size)

    #     aligned = cv2.warpAffine(img, M, image_size, borderValue=0.0)
    #     return aligned

    def _open_rtsp_stream(self):
        gst = (
            f"rtspsrc location={self.rtsp_url} latency=100 ! "
            "rtph264depay ! h264parse ! nvv4l2decoder ! "
            "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
            "video/x-raw, format=BGR ! appsink drop=1"
        )
        cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
        return cap

    @staticmethod
    def _tlbr_to_tlwh(tlbr):
        x1, y1, x2, y2 = tlbr
        return [x1, y1, x2 - x1, y2 - y1]

    @staticmethod
    def _l2_normalize(vec):
        v = vec.astype(np.float32)
        return v / (norm(v) + 1e-8)

    @staticmethod
    def _cosine(a, b):
        return float(np.dot(a, b) / (norm(a) * norm(b) + 1e-8))

    def _detections_from_yolo(self, frame, min_confidence=0.3, min_h=10):
        """
        Chạy YOLO trên frame và trả về list của deep_sort.Detection
        """

        results = self.model(frame, verbose=False)
        detections = []
  
        for r in results:

            if not hasattr(r, "boxes") or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()  # N x 4
            confs = r.boxes.conf.cpu().numpy()  # N
            for box, conf in zip(xyxy, confs):
                x1, y1, x2, y2 = box.astype(int)
                w, h = x2 - x1, y2 - y1
                if conf < min_confidence or h < min_h or w <= 0 or h <= 0:
                    continue

                h_frame, w_frame = frame.shape[:2]
                x1c = max(0, min(x1, w_frame - 1))
                y1c = max(0, min(y1, h_frame - 1))
                x2c = max(0, min(x2, w_frame - 1))
                y2c = max(0, min(y2, h_frame - 1))
                face = frame[y1c:y2c, x1c:x2c] # ở đây
                if face.size == 0:
                    continue
                aligned_face = cv2.resize(face, (112, 112))
                emb = self._l2_normalize(self.trt.get_embedding(aligned_face))
                # if face.size != 0:
                #     if landmarks is not None:
                #         aligned_face = FaceDeepSort.align_face(frame, landmarks)
                #     else:
                #         aligned_face = cv2.resize(face, (112, 112))  # fallback
                #     emb = self._l2_normalize(self.trt.get_embedding(aligned_face))
                tlwh = [float(x1c), float(y1c), float(x2c - x1c), float(y2c - y1c)]
                detections.append(Detection(tlwh, float(conf), emb))
        return detections

    def run(self):

        if not self.cap.isOpened():
            print("not open RTSP")
            return
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("not frame camera")
                    break

                if self.gimbal is None:
                    H, W = frame.shape[:2]
                    self.gimbal = GimbalController(W, H)

                self.tracker.predict()

                # Nếu đã có track confirmed → có thể skip detector
                run_detector = not any(t.is_confirmed() and t.time_since_update <= 1 for t in self.tracker.tracks)
                detections = self._detections_from_yolo(frame, min_confidence=0.3, min_h=20) if run_detector else []
                self.tracker.update(detections)

                for track in self.tracker.tracks:
                    if not track.is_confirmed() or track.time_since_update > 1:
                        continue

                    x1, y1, x2, y2 = map(int, track.to_tlbr())
                    track_id = track.track_id

                    x_center = (x1 + x2) / 2
                    y_center = (y1 + y2) / 2
                    yaw, pitch = self.gimbal.compute_command(x_center, y_center)

                    emb = None
                    if hasattr(track, "features") and len(track.features) > 0:
                        emb = track.features[-1]
                    elif hasattr(track, "smooth_feat"):
                        emb = track.smooth_feat

                    if emb is None:
                        H, W = frame.shape[:2]
                        x1c = max(0, min(x1, W - 1)); y1c = max(0, min(y1, H - 1))
                        x2c = max(0, min(x2, W - 1)); y2c = max(0, min(y2, H - 1))
                        face = frame[y1c:y2c, x1c:x2c]
                        if face.size != 0:
                            aligned_face = cv2.resize(face, (112, 112))
                            emb = self._l2_normalize(self.trt.get_embedding(aligned_face))


                    label = f"ID {track_id}"
                    if emb is not None:
                        sim = self._cosine(emb, self.template)

                        if sim >= self.recognition_threshold:
                            if track_id not in self.id_to_label:
                                self.id_to_label[track_id] = "HI-Linh"
                            label = f"{self.id_to_label[track_id]} ID{track_id} ({sim:.2f})"
                            print(label)
                            now = time.time()
                            if now - self.last_send_time > 0.01:  # tần số ~100 Hz
                                self.gimbal.send_command(yaw, pitch)
                                self.last_send_time = now
                        else:
                            label = (f"{self.id_to_label.get(track_id,'Unknown')} ID{track_id} ({sim:.2f})"
                                     if track_id in self.id_to_label else
                                     f"Unknown ID{track_id} ({sim:.2f})")
                            print(label)

                    # Vẽ
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                    cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
        except Exception as e:
            print("break:", e)
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
     
if __name__ == "__main__":
    TEMPLATE_PATH = "/home/jetsonpro/Desktop/AI_detect/YoLo/Pack_Code_Root/detect/person5_template.npy"
    TRT_ENGINE   = "/home/jetsonpro/Desktop/AI_detect/YoLo/Pack_Code_Root/detect/w600k_r50.engine"
    YOLO_ENGINE  = "/home/jetsonpro/Desktop/AI_detect/YoLo/models/yolov8n-face.engine"
    RTSP_URL     = "rtsp://192.168.144.108:554/main"

    app = FaceDeepSort(
        rtsp_url=RTSP_URL,
        yolo_engine_path=YOLO_ENGINE,
        trt_engine_path=TRT_ENGINE,
        template_path=TEMPLATE_PATH,
        max_cosine_distance=0.4,
        nn_budget=100,
        recognition_threshold=0.35,
        run_display=True
    )
    app.run()
