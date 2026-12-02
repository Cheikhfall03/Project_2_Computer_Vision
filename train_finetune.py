"""Fine-tune YOLOv8n on the Roboflow "License Plate Detector" dataset (v2, CC BY 4.0).

Download the dataset in YOLOv8 format from
https://universe.roboflow.com/snu-i6ovv/license-plate-detector-ogxxg/dataset/2
and extract it to data/license-plate-detector/ before running this script.
"""
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model.train(data="data/license-plate-detector/data.yaml", epochs=50, imgsz=640, batch=16)
