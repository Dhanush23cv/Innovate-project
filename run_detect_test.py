import cv2
import numpy as np

img = np.full((480, 640, 3), 255, dtype=np.uint8)
cv2.putText(img, 'Test Plate', (100, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
cv2.imwrite('data/test_image.jpg', img)
print('created data/test_image.jpg')
