import os
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def download_weights(weights_path: Path):
    if weights_path.exists():
        return
    print(f"Downloading YOLOv7 weights to {weights_path}...")
    import gdown

    dl_url = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt"
    gdown.download(dl_url, str(weights_path), quiet=False)


def render_box(frame, xyxy, conf, cls_name):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    label = f"{cls_name} {conf:.2f}"
    t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    cv2.rectangle(frame, (x1, y1 - t_size[1] - 6), (x1 + t_size[0] + 2, y1), (0, 255, 0), -1)
    cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def main():
    parser = argparse.ArgumentParser(description="Real-time number plate detection using YOLOv7")
    parser.add_argument("--source", default="0", help="Video source (0 for webcam, path to video/image)")
    parser.add_argument("--weights", default="weights/yolov7.pt", help="Path to YOLOv7 weights")
    parser.add_argument("--img-size", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf-thres", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--save-crops", action="store_true", help="Save cropped detections")
    parser.add_argument("--out", default="runs/detect", help="Save results folder")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--class-id", type=int, default=0, help="Class id for license plate in your model (custom training)")
    args = parser.parse_args()

    source = args.source
    source_is_int = source.isdigit()

    project_dir = Path(args.out)
    project_dir.mkdir(parents=True, exist_ok=True)

    weights_path = Path(args.weights)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found at {weights_path}.\nRun setup or download manually.")

    print("Loading YOLOv7 model...")
    model = torch.hub.load('WongKinYiu/yolov7', 'custom', str(weights_path), source='github')
    model.conf = args.conf_thres
    model.iou = args.iou_thres
    model.classes = [args.class_id]
    model.to(args.device or 'cuda' if torch.cuda.is_available() else 'cpu')

    if source_is_int:
        capture = cv2.VideoCapture(int(source))
    else:
        capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    print("Started detection. Press ESC to exit.")
    frame_id = 0
    while True:
        ret, frame = capture.read()
        if not ret:
            break

        frame_id += 1
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = model(img, size=args.img_size)
        preds = results.xyxy[0].cpu().numpy() if hasattr(results, 'xyxy') else np.zeros((0, 6))

        for idx, det in enumerate(preds):
            x1, y1, x2, y2, conf, cls = det
            if conf < args.conf_thres:
                continue
            cls_name = f"class_{int(cls)}"
            render_box(frame, (x1, y1, x2, y2), conf, cls_name)

            if args.save_crops:
                crop = frame[int(y1):int(y2), int(x1):int(x2)]
                if crop.size > 0:
                    crop_file = project_dir / f"crop_{frame_id}_{idx}.jpg"
                    cv2.imwrite(str(crop_file), crop)

        cv2.imshow("Number Plate Detection", frame)

        if cv2.waitKey(1) == 27:
            break

    capture.release()
    cv2.destroyAllWindows()
    print(f"Detection finished. Results folder: {project_dir}")


if __name__ == "__main__":
    main()
