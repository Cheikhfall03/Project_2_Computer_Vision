# License plate detection and vehicle tracking

Detects licence plates in images and videos with a fine-tuned YOLOv8n model, detects vehicles with the COCO-pretrained YOLOv8n, and tracks them across frames with SORT. A Streamlit app lets you upload an image or a video and returns the annotated output, a detection log, MOT tracking metrics and a heatmap of detection zones. An optional sound alert plays when a plate is detected.

Group project for a computer vision course (2025). Live demo: [project2computervision.streamlit.app](https://project2computervision.streamlit.app/)

## Model

| Item | Value |
|---|---|
| Base model | YOLOv8n (Ultralytics), COCO-pretrained |
| Fine-tuning data | [License Plate Detector v2](https://universe.roboflow.com/snu-i6ovv/license-plate-detector-ogxxg/dataset/2) (Roboflow Universe, CC BY 4.0), 395 images, one class |
| Training | 50 epochs, image size 640, batch 16 |
| Weights | `weights/license_plate_yolov8n.pt` (best epoch) |

Validation results at the best epoch (81 validation images):

| Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|
| 0.976 | 0.986 | 0.984 | 0.862 |

These numbers come from the validation split that was also used to select the checkpoint, so they are optimistic; they were not measured on the held-out test split. Training curves: [docs/training_results.png](docs/training_results.png).

## Run locally

```bash
git clone https://github.com/Cheikhfall03/Project_2_Computer_Vision.git
cd Project_2_Computer_Vision
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The vehicle model (`yolov8n.pt`) is downloaded automatically by Ultralytics on first run. A sample video is in `samples/plate.mp4`.

Command line, without the app:

```bash
python main.py --filepath samples/plate.mp4 --threshold 0.5 --show-cars
```

Results are written to `output/` (annotated video, detection log CSV, MOT metrics, heatmap).

## Retrain

Download the dataset in YOLOv8 format from the Roboflow link above, extract it to `data/license-plate-detector/`, then run `python train_finetune.py`. `ground_truth.py` converts the test labels to a CSV of ground-truth boxes.

## Project structure

```text
app.py              Streamlit interface
main.py             command-line entry point
predict_image.py    plate (and optional vehicle) detection on images
predict_video.py    detection, SORT tracking, MOT metrics, heatmap, alert on videos
car_detection.py    vehicle detection with COCO YOLOv8n
sort.py             SORT tracker
train_finetune.py   fine-tuning script
ground_truth.py     test labels to ground-truth CSV
weights/            fine-tuned plate detector
samples/            sample input video
docs/               course report and training curves
```

## Credits

Dataset: License Plate Detector by a Roboflow Universe user, CC BY 4.0. Detection: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). Tracking: [SORT](https://github.com/abewley/sort) by Alex Bewley (`sort.py`, GPL-3.0, header kept).
