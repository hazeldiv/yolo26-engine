import os
import sys
import time
import argparse
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolo26vk import Detector, letterbox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def timed(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return np.array(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=100)
    args = ap.parse_args()

    images = [os.path.join(ROOT, f) for f in ("000041.jpg", "000068.jpg", "000077.jpg")]
    imgs = [Image.open(p) for p in images]
    canvases = [letterbox(im, 640)[0] for im in imgs]
    chws = [np.ascontiguousarray(c.transpose(2, 0, 1).astype(np.float32) / 255.0) for c in canvases]
    variants = [("n", os.path.join(ROOT, "model", "nano.onnx")),
                ("s", os.path.join(ROOT, "model", "small.onnx")),
                ("m", os.path.join(ROOT, "model", "yolo26m.onnx"))]
    print("%-6s %14s %14s %12s" % ("model", "infer_chw_ms", "detect_ms", "infer_FPS"))
    for name, onnx_path in variants:
        with Detector(onnx_path) as det:
            def run_infer():
                for c in chws:
                    det.infer_chw(c)

            def run_detect():
                for im in imgs:
                    det.detect(im)

            ti = timed(run_infer, args.warmup, args.runs) / len(chws)
            td = timed(run_detect, args.warmup, args.runs) / len(imgs)
            print("%-6s %14.2f %14.2f %12.1f" % (name, ti.mean(), td.mean(), 1000.0 / ti.mean()))


if __name__ == "__main__":
    main()
