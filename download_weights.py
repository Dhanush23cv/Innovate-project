from pathlib import Path
import gdown

p = Path('weights/yolov7.pt')
url = 'https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt'
print('exist', p.exists())
if not p.exists():
    print('downloading')
    gdown.download(url, str(p), quiet=False)
    print('done', p.exists())
else:
    print('already exists')
