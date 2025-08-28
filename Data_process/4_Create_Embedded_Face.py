import cv2
import os
import numpy as np
import onnxruntime as ort
from numpy.linalg import norm
from sklearn.cluster import KMeans

INPUT_DIR = "/home/jetsonpro/Desktop/AI_detect/YoLo/dataset/Label_5"
OUTPUT_TEMPLATE = "person5_template.npy"

ONNX_PATH = os.path.expanduser("~/.insightface/models/buffalo_l/w600k_r50.onnx")

print("Loading ArcFace ONNX model...")
sess = ort.InferenceSession(
    ONNX_PATH,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
input_name = sess.get_inputs()[0].name
    

def get_embedding(img):

    img = cv2.resize(img, (112,112))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 127.5 - 1.0   # chuẩn hóa [-1,1]
    img = np.transpose(img, (2,0,1))             # CHW
    img = np.expand_dims(img, axis=0)

    # run inference
    emb = sess.run(None, {input_name: img})[0]
    emb = emb[0]
    return emb / norm(emb)   

embeddings = []

for filename in os.listdir(INPUT_DIR):
    path = os.path.join(INPUT_DIR, filename)
    img = cv2.imread(path)
    if img is None:
        print("Không đọc được ảnh:", path)
        break

    emb = get_embedding(img)
    embeddings.append(emb)


if len(embeddings) == 0:
    raise RuntimeError("Không tạo được embedding nào. Kiểm tra dataset!")

def mean_template(embeddings):
    embeddings = np.array(embeddings)
    # template = embeddings.mean(axis=0)
    template = embeddings.median(axis=0)
    template = template / norm(template)
    return template

def cluster_Kmean(a):
    embeddings = np.array(a)

    embeddings_norm = a / np.linalg.norm(a, axis=1, keepdims=True)

    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings_norm)

    largest_cluster = np.argmax(np.bincount(labels))


    template_cluster = cluster_embeddings.mean(axis=0)
    template_cluster = template_cluster / norm(template_cluster)
    return template_cluster
cluster_Kmean(embeddings)

np.save(OUTPUT_TEMPLATE, cluster_Kmean(embeddings))
print(f"Saved template: {OUTPUT_TEMPLATE}")
print("Template shape:", cluster_Kmean(embeddings).shape)
