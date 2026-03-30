"""
export_model.py  –  Run ONCE on a PC with 'ultralytics' installed.
Exports yolo26n.pt → yolo26n.onnx using YOLO26's NMS-free one-to-one head.

ONNX output shape: (1, 300, 6)  →  [x1, y1, x2, y2, confidence, class_id]
No post-processing NMS required on the Pi side.

Install:  pip install "ultralytics>=8.3.0"
Run:      python export_model.py
Copy:     yolo26n.onnx  →  Raspberry Pi (same folder as app.py)
"""

from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # auto-downloads yolo26n.pt on first run

model.export(
    format="onnx",
    imgsz=640,
    simplify=True,
    opset=17,
    end2end=True,   # YOLO26 default – NMS-free, output shape (1, 300, 6)
    dynamic=False,
    half=False,     # FP32 — required for Pi CPU / onnxruntime ARM
)

print("✅  yolo26n.onnx ready. Copy it to the Raspberry Pi alongside app.py")
