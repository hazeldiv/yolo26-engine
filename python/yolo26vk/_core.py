import ast
import ctypes
import os
import shutil
import time
import numpy as np

from ._results import Results


class YoloDetection(ctypes.Structure):
    _fields_ = [
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("score", ctypes.c_float),
        ("cls", ctypes.c_int),
    ]


_DET_DTYPE = np.dtype([("x1", "<f4"), ("y1", "<f4"), ("x2", "<f4"),
                       ("y2", "<f4"), ("score", "<f4"), ("cls", "<i4")])

_MASK_GRID = 640


def _default_dll():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "yolo26.dll"),
        os.path.join(here, "..", "..", "bin", "yolo26.dll"),
    ):
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return "yolo26.dll"


def _default_shader():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "shader"),
        os.path.join(here, "..", "..", "bin", "shader"),
    ):
        if os.path.isdir(cand):
            return os.path.abspath(cand)
    return "shader"


DLL_PATH = _default_dll()
SHADER_DIR = _default_shader()


def _to_bgr(image):
    if hasattr(image, "convert") and hasattr(image, "size"):
        img = np.asarray(image.convert("RGB"))[:, :, ::-1]
    else:
        img = np.asarray(image)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            if img.size == 0 or float(img.max()) <= 1.0:
                img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def _to_rgb(image):
    return _bgr_to_rgb(_to_bgr(image))


def _bgr_to_rgb(img):
    try:
        import cv2
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except ImportError:
        return np.ascontiguousarray(img[:, :, ::-1])


def _rgb_to_bgr(img):
    try:
        import cv2
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    except ImportError:
        return np.ascontiguousarray(img[:, :, ::-1])


def _rgb_and_bgr(image):
    if hasattr(image, "convert") and hasattr(image, "size"):
        rgb = np.asarray(image.convert("RGB"))
        return rgb, _rgb_to_bgr(rgb)
    bgr = _to_bgr(image)
    return _bgr_to_rgb(bgr), bgr


def _to_chw(canvas):
    try:
        import cv2
        return cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, swapRB=False)[0]
    except ImportError:
        chw = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
        chw *= 1.0 / 255.0
        return chw


def _bilinear(img, w, h):
    sh, sw = img.shape[:2]
    ys = np.clip((np.arange(h) + 0.5) * sh / h - 0.5, 0, sh - 1)
    xs = np.clip((np.arange(w) + 0.5) * sw / w - 0.5, 0, sw - 1)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    a = img[y0][:, x0]
    b = img[y0][:, x1]
    c = img[y1][:, x0]
    d = img[y1][:, x1]
    out = a * (1 - wy) * (1 - wx) + b * (1 - wy) * wx + c * wy * (1 - wx) + d * wy * wx
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _resize(img, w, h):
    try:
        import cv2
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        pass
    try:
        import PIL.Image as Image
        return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
    except ImportError:
        return _bilinear(img, w, h)


def _letterbox(img, new_shape=640, color=114):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    canvas = np.full((new_shape, new_shape, 3), color, dtype=np.uint8)
    top = (new_shape - nh) // 2
    left = (new_shape - nw) // 2
    canvas[top:top + nh, left:left + nw] = _resize(img, nw, nh)
    return canvas, r, left, top


def letterbox(image, new_shape=640, color=114):
    return _letterbox(_to_rgb(image), new_shape, color)


def _resolve_model(path):
    if not str(path).lower().endswith(".pt"):
        return path
    src = os.path.abspath(path)
    cache_dir = os.path.join(os.path.dirname(src), "_engine")
    out = os.path.join(cache_dir, os.path.splitext(os.path.basename(src))[0] + ".onnx")
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(src):
        return out
    try:
        from ultralytics import YOLO
    except ImportError:
        raise RuntimeError(
            "loading a .pt model requires ultralytics; install it with "
            "'pip install ultralytics' or export to ONNX first")
    os.makedirs(cache_dir, exist_ok=True)
    staged = os.path.join(cache_dir, os.path.basename(src))
    shutil.copy2(src, staged)
    try:
        exported = os.path.abspath(YOLO(staged).export(
            format="onnx", imgsz=640, opset=14, simplify=True, nms=False))
    finally:
        if os.path.exists(staged):
            os.remove(staged)
    if not os.path.exists(exported):
        raise RuntimeError("failed to export %s to ONNX" % src)
    if exported != out:
        shutil.move(exported, out)
    return out


class Detector:
    def __init__(self, onnx_path):
        onnx_path = _resolve_model(onnx_path)
        self._dll = ctypes.CDLL(DLL_PATH)
        self._dll.yolo_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p,
                                        ctypes.POINTER(ctypes.c_void_p)]
        self._dll.yolo_open.restype = ctypes.c_int
        self._dll.yolo_infer.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                         ctypes.POINTER(YoloDetection), ctypes.c_int,
                                         ctypes.POINTER(ctypes.c_int)]
        self._dll.yolo_infer.restype = ctypes.c_int
        self._dll.yolo_close.argtypes = [ctypes.c_void_p]
        self._dll.yolo_last_error.restype = ctypes.c_char_p
        self._dll.yolo_names.argtypes = [ctypes.c_void_p]
        self._dll.yolo_names.restype = ctypes.c_char_p
        self._dll.yolo_task.argtypes = [ctypes.c_void_p]
        self._dll.yolo_task.restype = ctypes.c_int
        self._dll.yolo_mask_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                             ctypes.POINTER(ctypes.c_int),
                                             ctypes.POINTER(ctypes.c_int),
                                             ctypes.POINTER(ctypes.c_int)]
        self._dll.yolo_mask_info.restype = ctypes.c_int
        self._dll.yolo_infer_seg.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                             ctypes.POINTER(YoloDetection), ctypes.c_int,
                                             ctypes.POINTER(ctypes.c_int),
                                             ctypes.POINTER(ctypes.c_float)]
        self._dll.yolo_infer_seg.restype = ctypes.c_int
        self._dll.yolo_read_masks.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte),
                                              ctypes.c_int]
        self._dll.yolo_read_masks.restype = ctypes.c_int

        self._handle = ctypes.c_void_p()
        rc = self._dll.yolo_open(onnx_path.encode("utf-8"), SHADER_DIR.encode("utf-8"),
                                 ctypes.byref(self._handle))
        if rc != 0:
            raise RuntimeError("yolo_open failed: %s" % self._dll.yolo_last_error().decode())
        self._buf = (ctypes.c_float * (3 * 640 * 640))()
        self._dets = (YoloDetection * 300)()
        self._n = ctypes.c_int(0)
        self._coeffs = None
        self._masks = None
        self.mask_channels = 0
        self.mask_height = 0
        self.mask_width = 0
        self.max_masks = 0
        self.names = self._parse_names()
        self.task = "segment" if self._dll.yolo_task(self._handle) == 1 else "detect"
        if self.task == "segment":
            ch = ctypes.c_int(0)
            mh = ctypes.c_int(0)
            mw = ctypes.c_int(0)
            mm = ctypes.c_int(0)
            if self._dll.yolo_mask_info(self._handle, ctypes.byref(ch), ctypes.byref(mh),
                                        ctypes.byref(mw), ctypes.byref(mm)) != 0:
                raise RuntimeError("yolo_mask_info failed")
            self.mask_channels = ch.value
            self.mask_height = mh.value
            self.mask_width = mw.value
            self.max_masks = mm.value
            self._coeffs = (ctypes.c_float * (300 * self.mask_channels))()
            self._masks = (ctypes.c_ubyte * (self.max_masks * _MASK_GRID * _MASK_GRID))()

    def _parse_names(self):
        raw = self._dll.yolo_names(self._handle)
        if not raw:
            return {}
        try:
            return ast.literal_eval(raw.decode("utf-8"))
        except (ValueError, SyntaxError):
            return {}

    def infer_chw(self, chw):
        arr = np.ascontiguousarray(chw, dtype=np.float32)
        ctypes.memmove(self._buf, arr.ctypes.data, arr.nbytes)
        rc = self._dll.yolo_infer(self._handle, self._buf, self._dets, 300, ctypes.byref(self._n))
        if rc != 0:
            raise RuntimeError("yolo_infer failed: %s" % self._dll.yolo_last_error().decode())
        return self._collect()

    def _infer_raw(self, chw):
        arr = np.ascontiguousarray(chw, dtype=np.float32)
        ctypes.memmove(self._buf, arr.ctypes.data, arr.nbytes)
        if self.task == "segment":
            rc = self._dll.yolo_infer_seg(self._handle, self._buf, self._dets, 300,
                                          ctypes.byref(self._n), self._coeffs)
            if rc != 0:
                raise RuntimeError("yolo_infer_seg failed: %s"
                                   % self._dll.yolo_last_error().decode())
        else:
            rc = self._dll.yolo_infer(self._handle, self._buf, self._dets, 300,
                                      ctypes.byref(self._n))
            if rc != 0:
                raise RuntimeError("yolo_infer failed: %s" % self._dll.yolo_last_error().decode())
        return self._collect()

    def _read_masks(self, n):
        n = min(n, self.max_masks)
        if n <= 0:
            return np.zeros((0, _MASK_GRID, _MASK_GRID), dtype=np.uint8)
        if self._dll.yolo_read_masks(self._handle, self._masks, n) != 0:
            raise RuntimeError("yolo_read_masks failed: %s" % self._dll.yolo_last_error().decode())
        arr = np.frombuffer(self._masks, dtype=np.uint8, count=n * _MASK_GRID * _MASK_GRID)
        return arr.reshape(n, _MASK_GRID, _MASK_GRID)

    def detect(self, image, conf=0.25):
        t0 = time.perf_counter()
        rgb, orig_img = _rgb_and_bgr(image)
        orig_shape = orig_img.shape[:2]
        canvas, gain, pad_x, pad_y = _letterbox(rgb, 640)
        chw = _to_chw(canvas)
        t1 = time.perf_counter()
        dets = self._infer_raw(chw)
        t2 = time.perf_counter()
        masks = None
        if self.task == "segment":
            n = dets.shape[0]
            kept = min(n, self.max_masks)
            raw = self._read_masks(kept)
            keep = dets[:, 4] >= conf
            if n > kept:
                keep[kept:] = False
            idx = np.flatnonzero(keep)
            dets = dets[idx]
            masks = raw[idx]
            if dets.shape[0]:
                nonempty = masks.reshape(masks.shape[0], -1).max(axis=1) > 0
                dets = dets[nonempty]
                masks = masks[nonempty]
        elif dets.shape[0]:
            dets = dets[dets[:, 4] >= conf]
        t3 = time.perf_counter()
        if dets.shape[0]:
            dets[:, 0] = (dets[:, 0] - pad_x) / gain
            dets[:, 1] = (dets[:, 1] - pad_y) / gain
            dets[:, 2] = (dets[:, 2] - pad_x) / gain
            dets[:, 3] = (dets[:, 3] - pad_y) / gain
        speed = {"preprocess": (t1 - t0) * 1000.0, "inference": (t2 - t1) * 1000.0,
                 "postprocess": (t3 - t2) * 1000.0}
        path = getattr(image, "filename", None)
        return [Results(dets, self.names, orig_img, path, speed, orig_shape, masks)]

    def __call__(self, image, conf=0.25):
        return self.detect(image, conf=conf)

    def _collect(self):
        view = np.frombuffer(self._dets, dtype=_DET_DTYPE, count=300)
        out = np.empty((self._n.value, 6), dtype=np.float32)
        out[:, 0] = view["x1"][:self._n.value]
        out[:, 1] = view["y1"][:self._n.value]
        out[:, 2] = view["x2"][:self._n.value]
        out[:, 3] = view["y2"][:self._n.value]
        out[:, 4] = view["score"][:self._n.value]
        out[:, 5] = view["cls"][:self._n.value]
        return out

    def close(self):
        if self._handle:
            self._dll.yolo_close(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
