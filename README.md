# Real-Time Number Plate Detection using YOLOv7

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/your-user/RealTimePlateDetection/actions/workflows/python-app.yml/badge.svg)](https://github.com/your-user/RealTimePlateDetection/actions/workflows/python-app.yml)

This project provides a working pipeline for number plate detection using YOLOv7 for traffic monitoring and surveillance.

## Project Structure

- `detect_plate.py` - Real-time detection script (webcam/video/image) using YOLOv7.
- `train_plate.py` - Training wrapper for YOLOv7 custom dataset.
- `data/plate.yaml` - Dataset configuration for custom license plate dataset.
- `requirements.txt` - Python dependencies.
- `.gitignore` - Files to ignore in git.

## Setup

1. Clone this repository (or copy files into a folder):

   ```powershell
   git clone https://github.com/your-user/RealTimePlateDetection.git
   cd RealTimePlateDetection
   ```

2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   python -m pip install gdown
   ```

3. Clone YOLOv7 repository inside project root:

   ```powershell
   git clone https://github.com/WongKinYiu/yolov7.git yolov7
   cd yolov7
   pip install -r requirements.txt
   cd ..
   ```

4. Download YOLOv7 weights:

   ```powershell
   mkdir weights
   python -c "import gdown; gdown.download('https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt','weights/yolov7.pt',quiet=False)"
   ```

## Prepare custom dataset

1. Organize dataset as YOLO format:

   - `data/images/train/*.jpg`
   - `data/images/val/*.jpg`
   - `data/labels/train/*.txt`
   - `data/labels/val/*.txt`

2. Update `data/plate.yaml` if needed.

## Train custom number plate detector

```powershell
python train_plate.py --data data/plate.yaml --weights weights/yolov7.pt --img-size 640 --batch 16 --epochs 100 --name plate_exp
```

After training, best weights are in `yolov7/runs/train/plate_exp/weights/best.pt`.

## Run detection

```powershell
python detect_plate.py --source 0 --weights yolov7/runs/train/plate_exp/weights/best.pt --conf-thres 0.35 --iou-thres 0.45 --save-crops --out runs/detect
```

For video file:

```powershell
python detect_plate.py --source path/to/video.mp4 --weights yolov7/runs/train/plate_exp/weights/best.pt
```

## Notes

- `detect_plate.py` is designed for a custom model where class-0 is number plate.
- For generic COCO-based weights, class mapping differs; adjust `--class-id` accordingly.
- You can integrate OCR (Tesseract) on cropped plates for text recognition.

## Optional: OCR pipeline

Add this after loading model detections in `detect_plate.py`:

	tess_img = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
	_, tess_img = cv2.threshold(tess_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
	import pytesseract
	text = pytesseract.image_to_string(tess_img, config='--psm 6')
	print('Plate text', text)
