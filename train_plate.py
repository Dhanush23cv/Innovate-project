import os
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv7 for number plate detection')
    parser.add_argument('--data', type=str, default='data/plate.yaml', help='Path to dataset YAML file')
    parser.add_argument('--cfg', type=str, default='cfg/training/yolov7.yaml', help='Model config file')
    parser.add_argument('--weights', type=str, default='weights/yolov7.pt', help='Pretrained weights file')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--name', type=str, default='plate_exp', help='Experiment name')
    parser.add_argument('--device', type=str, default='', help='CUDA device (0,1, etc) or empty for auto')
    args = parser.parse_args()

    # Assuming yolov7 repo is cloned at project root/yolov7
    yolov7_path = os.path.join(os.path.dirname(__file__), 'yolov7')
    if not os.path.isdir(yolov7_path):
        raise FileNotFoundError('yolov7 directory not found. Please clone https://github.com/WongKinYiu/yolov7 into project root.')

    command = [
        'python', 'train.py',
        '--img', str(args.img_size),
        '--batch', str(args.batch),
        '--epochs', str(args.epochs),
        '--data', args.data,
        '--cfg', args.cfg,
        '--weights', args.weights,
        '--name', args.name,
    ]
    if args.device:
        command += ['--device', args.device]

    print('Running training command: ' + ' '.join(command))
    subprocess.run(command, cwd=yolov7_path, check=True)


if __name__ == '__main__':
    main()
