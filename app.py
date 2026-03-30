"""
app.py  –  YOLO26n ONNX + Picamera2 + MJPEG Flask stream
─────────────────────────────────────────────────────────
Pi setup:
    sudo apt install -y python3-picamera2
    pip install flask onnxruntime opencv-python-headless numpy

Run:  python app.py
Open: http://<pi-ip>:5000
"""

import threading
import time
import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, Response, jsonify
from picamera2 import Picamera2

# ─── Configuration ────────────────────────────────────────────────────────────
MODEL_PATH      = "yolo26n.onnx"
INFERENCE_SIZE  = 640       # must match the imgsz used during export
CONF_THRESHOLD  = 0.45      # minimum confidence to draw a box
CAMERA_WIDTH    = 640
CAMERA_HEIGHT   = 480
STREAM_QUALITY  = 80        # JPEG quality 0-100
PORT            = 5000

# COCO 80-class labels (YOLO26n trained on COCO)
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
    "backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
    "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl",
    "banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza",
    "donut","cake","chair","couch","potted plant","bed","dining table","toilet",
    "tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
    "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush"
]

# ─── Colour palette (one per class, consistent across frames) ─────────────────
rng = np.random.default_rng(42)
PALETTE = (rng.random((len(COCO_CLASSES), 3)) * 180 + 50).astype(int).tolist()

INFER_EVERY     = 15        # run YOLO every Nth frame per camera

# ─── Thread-safe frame buffer ─────────────────────────────────────────────────
class FrameBuffer:
    def __init__(self):
        self._frame   = None
        self._lock    = threading.Condition()
        self.fps      = 0.0
        self.det_count = 0
        self.det_list  = []          # [(label, conf), ...]

    def write(self, frame, fps, det_count, det_list):
        with self._lock:
            self._frame    = frame
            self.fps       = fps
            self.det_count = det_count
            self.det_list  = det_list
            self._lock.notify_all()

    def read(self):
        with self._lock:
            self._lock.wait()
            return self._frame

buffer0 = FrameBuffer()   # camera 0
buffer1 = FrameBuffer()   # camera 1

# ─── Shared ONNX session (thread-safe with lock) ─────────────────────────────
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session    = ort.InferenceSession(MODEL_PATH, sess_options=opts,
                                  providers=["CPUExecutionProvider"])
inp_name   = session.get_inputs()[0].name
out_name   = session.get_outputs()[0].name
model_lock = threading.Lock()         # serialise ONNX calls across cameras

# ─── Per-camera capture + draw thread ─────────────────────────────────────────
def camera_thread(cam_id, buf):
    cam = Picamera2(cam_id)
    cfg = cam.create_preview_configuration(
        main={"format": "YUV420", "size": (CAMERA_WIDTH, CAMERA_HEIGHT)}
    )
    cam.configure(cfg)
    cam.start()
    time.sleep(0.5)

    t_prev = time.time()
    frame_count = 0
    dets = np.empty((0, 6))

    while True:
        yuv = cam.capture_array()
        frame_gray = yuv[:CAMERA_HEIGHT, :CAMERA_WIDTH]
        orig_h, orig_w = frame_gray.shape[:2]
        frame_count += 1

        # ── Run inference every 6th frame ────────────────────────────────────
        if frame_count % INFER_EVERY == 1:
            resized = cv2.resize(frame_gray, (INFERENCE_SIZE, INFERENCE_SIZE))
            blob = np.stack([resized, resized, resized], axis=0).astype(np.float32) / 255.0
            blob = blob[np.newaxis]

            with model_lock:
                preds = session.run([out_name], {inp_name: blob})[0]
            dets = preds[0]
            mask = dets[:, 4] >= CONF_THRESHOLD
            dets = dets[mask]

        # ── Scale & draw ─────────────────────────────────────────────────────
        sx = orig_w / INFERENCE_SIZE
        sy = orig_h / INFERENCE_SIZE
        frame_bgr = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
        det_list = []

        for det in dets:
            x1, y1, x2, y2, conf, cls_raw = det
            cls_id = int(cls_raw)
            label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
            det_list.append((label, float(conf)))

            x1 = int(x1 * sx); y1 = int(y1 * sy)
            x2 = int(x2 * sx); y2 = int(y2 * sy)

            color = tuple(PALETTE[cls_id % len(PALETTE)])
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

            caption = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame_bgr, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame_bgr, caption, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        t_now = time.time()
        fps = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        cv2.putText(frame_bgr, f"Cam{cam_id} YOLO26n {fps:.1f} FPS",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv2.LINE_AA)

        _, jpeg = cv2.imencode(".jpg", frame_bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY])
        buf.write(jpeg.tobytes(), fps, len(det_list), det_list)

# ─── Flask app ────────────────────────────────────────────────────────────────
app = Flask(__name__)

def generate_mjpeg(buf):
    while True:
        frame = buf.read()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

@app.route("/")
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>YOLO26n Dual Camera</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #0f0f0f; color: #e0e0e0;
    display: flex; flex-direction: column;
    align-items: center; padding: 1.5rem; gap: 1rem; min-height: 100dvh;
  }
  header { text-align: center; }
  header h1 { font-size: 1.4rem; font-weight: 600; letter-spacing: .04em; color: #fff; }
  header p  { font-size: .8rem; color: #888; margin-top: .25rem; }
  .streams { display: flex; gap: 1rem; flex-wrap: wrap; justify-content: center; }
  .cam-box {
    border-radius: 8px; overflow: hidden;
    box-shadow: 0 8px 32px rgba(0,0,0,.6);
    max-width: 100%; width: 480px;
  }
  .cam-box img { display: block; width: 100%; height: auto; }
  .cam-label { text-align: center; font-size: .75rem; color: #888; padding: .4rem 0; background: #1a1a1a; }
  .stats-row {
    display: flex; gap: 1.5rem; font-size: .85rem; color: #aaa; justify-content: center;
  }
  .stats-row b { color: #4fc3f7; }
  .det-box {
    width: 100%; max-width: 480px;
    background: #1a1a1a; border-radius: 8px;
    padding: .75rem 1rem; font-size: .8rem;
    max-height: 140px; overflow-y: auto;
  }
  .det-box h2 { font-size: .85rem; color: #888; margin-bottom: .5rem; font-weight: 500; }
  .det-item {
    display: flex; justify-content: space-between;
    padding: .2rem 0; border-bottom: 1px solid #2a2a2a; color: #ccc;
  }
  .det-item:last-child { border-bottom: none; }
  .det-conf { color: #81c784; font-variant-numeric: tabular-nums; }
  .no-det { color: #555; font-style: italic; }
</style>
</head>
<body>
<header>
  <h1>YOLO26n · Dual Camera Detection</h1>
  <p>NMS-Free · ONNX Runtime · Picamera2 · MJPEG</p>
</header>

<div class="streams">
  <div>
    <div class="cam-box"><img src="/video_feed/0" alt="Camera 0"></div>
    <div class="cam-label">Camera 0</div>
    <div class="stats-row">
      <span>FPS: <b id="fps0">--</b></span>
      <span>Det: <b id="count0">--</b></span>
    </div>
    <div class="det-box">
      <h2>Cam 0 Detections</h2>
      <div id="det0"><span class="no-det">Waiting…</span></div>
    </div>
  </div>
  <div>
    <div class="cam-box"><img src="/video_feed/1" alt="Camera 1"></div>
    <div class="cam-label">Camera 1</div>
    <div class="stats-row">
      <span>FPS: <b id="fps1">--</b></span>
      <span>Det: <b id="count1">--</b></span>
    </div>
    <div class="det-box">
      <h2>Cam 1 Detections</h2>
      <div id="det1"><span class="no-det">Waiting…</span></div>
    </div>
  </div>
</div>

<script>
  function renderDets(list, elId) {
    const el = document.getElementById(elId);
    if (!list.length) { el.innerHTML = '<span class="no-det">No objects</span>'; return; }
    el.innerHTML = list.map(i =>
      `<div class="det-item"><span>${i.label}</span><span class="det-conf">${(i.conf*100).toFixed(1)}%</span></div>`
    ).join("");
  }
  async function poll() {
    try {
      const [r0, r1] = await Promise.all([fetch("/status/0"), fetch("/status/1")]);
      const [d0, d1] = await Promise.all([r0.json(), r1.json()]);
      document.getElementById("fps0").textContent   = d0.fps.toFixed(1);
      document.getElementById("count0").textContent = d0.det_count;
      renderDets(d0.detections, "det0");
      document.getElementById("fps1").textContent   = d1.fps.toFixed(1);
      document.getElementById("count1").textContent = d1.det_count;
      renderDets(d1.detections, "det1");
    } catch(e) {}
  }
  setInterval(poll, 500);
  poll();
</script>
</body>
</html>"""

@app.route("/video_feed/<int:cam_id>")
def video_feed(cam_id):
    buf = buffer0 if cam_id == 0 else buffer1
    return Response(generate_mjpeg(buf),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status/<int:cam_id>")
def status(cam_id):
    buf = buffer0 if cam_id == 0 else buffer1
    return jsonify({
        "fps":       round(buf.fps, 2),
        "det_count": buf.det_count,
        "detections": [{"label": l, "conf": round(c, 3)}
                        for l, c in buf.det_list]
    })

# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t0 = threading.Thread(target=camera_thread, args=(0, buffer0), daemon=True)
    t1 = threading.Thread(target=camera_thread, args=(1, buffer1), daemon=True)
    t0.start()
    t1.start()
    print(f"🚀  YOLO26n dual-cam stream at  http://0.0.0.0:{PORT}")
    app.run(host="0.0.0.0", port=PORT, threaded=True)
