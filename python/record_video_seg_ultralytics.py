import os
import time
import threading
from datetime import datetime

import cv2
import keyboard
import tkinter as tk
from ultralytics import YOLO

from capture import ScreenCapture

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "model", "foxhole-road-seg.pt")
OUT_DIR = os.path.join(ROOT, "videos")
CONF = 0.5
WRITE_FPS = 30.0
FPS_SMOOTH = 0.9

running = False
root = None
label = None


def update_label(value):
    if root is not None:
        try:
            root.after(0, lambda: label.config(text=value))
        except tk.TclError:
            pass


def record():
    global running
    model = YOLO(MODEL_PATH)
    capture = ScreenCapture()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "record_seg_ultralytics_%s.mp4" % datetime.now().strftime("%Y%m%d_%H%M%S"))
    writer = None
    fps = 0.0
    tg = td = te = 0.0
    prev = time.perf_counter()
    update_label("Recording (%s)..." % capture.backend)
    try:
        while running:
            t0 = time.perf_counter()
            frame = capture.grab()
            t1 = time.perf_counter()
            if frame is None:
                continue
            results = model.predict(frame, conf=CONF, verbose=False)[0]
            t2 = time.perf_counter()
            annotated = results.plot()
            masks = 0 if results.masks is None else len(results.masks)
            overlay = "FPS %.1f | grab %.0f seg %.0f enc %.0f | masks %d" % (fps, tg, td, te, masks)
            cv2.putText(annotated, overlay, (10, 34), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 0), 3, cv2.LINE_AA)
            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), WRITE_FPS, (w, h))
            writer.write(annotated)
            t3 = time.perf_counter()
            dt = t3 - prev
            prev = t3
            inst = 1.0 / dt if dt > 0 else 0.0
            fps = inst if fps == 0.0 else fps * FPS_SMOOTH + inst * (1.0 - FPS_SMOOTH)
            tg = (t1 - t0) * 1000.0 if tg == 0.0 else tg * FPS_SMOOTH + (t1 - t0) * 1000.0 * (1.0 - FPS_SMOOTH)
            td = (t2 - t1) * 1000.0 if td == 0.0 else td * FPS_SMOOTH + (t2 - t1) * 1000.0 * (1.0 - FPS_SMOOTH)
            te = (t3 - t2) * 1000.0 if te == 0.0 else te * FPS_SMOOTH + (t3 - t2) * 1000.0 * (1.0 - FPS_SMOOTH)
    finally:
        capture.close()
        if writer is not None:
            writer.release()
    update_label("Saved %s | press f2 to record" % os.path.basename(path))


def on_f2():
    global running
    running = not running
    if running:
        threading.Thread(target=record, daemon=True).start()


def on_closing():
    global running, root
    running = False
    root.destroy()
    root = None


def main():
    global root, label
    root = tk.Tk()
    root.title("YOLO26 seg recorder (ultralytics)")
    root.attributes("-topmost", True)
    root.geometry("360x100+100+100")
    label = tk.Label(root, text="Press f2 to start/stop recording",
                     font=("Arial", 10), wraplength=340)
    label.pack()
    root.protocol("WM_DELETE_WINDOW", on_closing)
    keyboard.add_hotkey("f2", on_f2)
    root.mainloop()


if __name__ == "__main__":
    main()
