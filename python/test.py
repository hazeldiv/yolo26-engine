import numpy as np
from PIL import Image
from yolo26vk import Detector
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img = np.random.randint(0, 255, (1920, 1080, 3))

onnx_path = os.path.join(ROOT, "model", "small.onnx")
model = Detector(onnx_path)

print(model.detect(img))
