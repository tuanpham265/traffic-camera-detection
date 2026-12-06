"""Export YOLOv8n (trained on COCO) to ONNX with the input of the service, 384 x 640: a 16:9 frame scaled to 640 x 360
fits with 12 gray rows above and below.

    pip install ultralytics
    python export_onnx.py          -> yolov8n.onnx (input "images", 1 x 3 x 384 x 640; output 1 x 84 x 5040)
"""
from ultralytics import YOLO

YOLO("yolov8n.pt").export(format="onnx", imgsz=[384, 640], simplify=True)
