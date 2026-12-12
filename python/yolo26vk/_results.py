import json
import numpy as np


class Tensor:
    def __init__(self, data):
        self._a = np.asarray(data)

    def cpu(self):
        return self

    def numpy(self):
        return self._a

    def tolist(self):
        return self._a.tolist()

    def item(self):
        return self._a.item()

    def astype(self, dtype):
        return Tensor(self._a.astype(dtype))

    @property
    def shape(self):
        return self._a.shape

    @property
    def ndim(self):
        return self._a.ndim

    @property
    def dtype(self):
        return self._a.dtype

    def __len__(self):
        return len(self._a)

    def __iter__(self):
        return iter(self._a)

    def __getitem__(self, idx):
        r = self._a[idx]
        return Tensor(r) if isinstance(r, np.ndarray) else r

    def __array__(self, dtype=None):
        return np.asarray(self._a, dtype=dtype)

    def __bool__(self):
        return bool(self._a.item())

    def __float__(self):
        return float(self._a.item())

    def __int__(self):
        return int(self._a.item())

    def __index__(self):
        return int(self._a.item())

    def __repr__(self):
        return repr(self._a)


class Boxes:
    def __init__(self, dets, orig_shape):
        self._dets = np.asarray(dets, dtype=np.float32).reshape(-1, 6)
        self.orig_shape = tuple(orig_shape)
        self.is_track = False
        self.id = None

    @property
    def data(self):
        return Tensor(self._dets)

    @property
    def xyxy(self):
        return Tensor(self._dets[:, :4])

    @property
    def conf(self):
        return Tensor(self._dets[:, 4])

    @property
    def cls(self):
        return Tensor(self._dets[:, 5].astype(np.int64))

    @property
    def xywh(self):
        b = self._dets[:, :4]
        out = np.empty_like(b)
        out[:, 0] = (b[:, 0] + b[:, 2]) * 0.5
        out[:, 1] = (b[:, 1] + b[:, 3]) * 0.5
        out[:, 2] = b[:, 2] - b[:, 0]
        out[:, 3] = b[:, 3] - b[:, 1]
        return Tensor(out)

    def _norm(self, a):
        h, w = self.orig_shape
        out = a.copy()
        out[:, [0, 2]] /= w
        out[:, [1, 3]] /= h
        return Tensor(out)

    @property
    def xyxyn(self):
        return self._norm(self.xyxy.numpy())

    @property
    def xywhn(self):
        return self._norm(self.xywh.numpy())

    def __len__(self):
        return len(self._dets)

    def __getitem__(self, idx):
        r = self._dets[idx]
        if r.ndim == 1:
            r = r.reshape(1, 6)
        return Boxes(r, self.orig_shape)


class Masks:
    def __init__(self, masks, orig_shape):
        arr = np.asarray(masks)
        if arr.ndim == 2:
            arr = arr[None, :]
        self._a = arr
        self.orig_shape = tuple(orig_shape)

    @property
    def data(self):
        return Tensor(self._a)

    def cpu(self):
        return self

    def numpy(self):
        return self._a

    def __len__(self):
        return len(self._a)

    def __getitem__(self, idx):
        r = self._a[idx]
        if r.ndim == 2:
            r = r[None, :]
        return Masks(r, self.orig_shape)

    def _contours(self):
        import cv2
        out = []
        for m in self._a:
            c = cv2.findContours(np.ascontiguousarray(m, dtype=np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)[0]
            if c:
                merged = [x.reshape(-1, 2) for x in c]
                pts = np.concatenate(merged) if len(merged) > 1 else merged[0]
            else:
                pts = np.zeros((0, 2), dtype=np.float32)
            out.append(np.asarray(pts, dtype=np.float32).reshape(-1, 2))
        return out

    def _scaled(self, normalize):
        h1, w1 = self._a.shape[1:3]
        h0, w0 = self.orig_shape
        gain = min(h1 / h0, w1 / w0)
        new_h, new_w = round(h0 * gain), round(w0 * gain)
        gain_y, gain_x = new_h / h0, new_w / w0
        pad_x = round((w1 - new_w) / 2 - 0.1)
        pad_y = round((h1 - new_h) / 2 - 0.1)
        out = []
        for pts in self._contours():
            if pts.size == 0:
                out.append(pts)
                continue
            p = pts.copy()
            p[:, 0] = (p[:, 0] - pad_x) / gain_x
            p[:, 1] = (p[:, 1] - pad_y) / gain_y
            p[:, 0] = np.clip(p[:, 0], 0, w0)
            p[:, 1] = np.clip(p[:, 1], 0, h0)
            if normalize:
                p[:, 0] /= w0
                p[:, 1] /= h0
            out.append(p)
        return out

    @property
    def xy(self):
        return self._scaled(False)

    @property
    def xyn(self):
        return self._scaled(True)

    @property
    def segments(self):
        return self._scaled(False)


class Results:
    def __init__(self, dets, names, orig_img, path, speed, orig_shape, masks=None):
        self.boxes = Boxes(dets, orig_shape)
        self.names = names or {}
        self.orig_img = orig_img
        self.path = path
        self.speed = speed
        self.masks = Masks(masks, orig_shape) if masks is not None else None
        self.keypoints = None
        self.probs = None
        self.obb = None

    def _name(self, c):
        if isinstance(self.names, dict):
            return self.names.get(int(c), str(int(c)))
        if isinstance(self.names, (list, tuple)) and 0 <= int(c) < len(self.names):
            return self.names[int(c)]
        return str(int(c))

    def __len__(self):
        return len(self.boxes)

    def __getitem__(self, idx):
        m = None
        if self.masks is not None and idx < len(self.masks):
            m = self.masks._a[idx]
        return Results(self.boxes._dets[idx], self.names, self.orig_img,
                       self.path, self.speed, self.boxes.orig_shape, m)

    def verbose(self):
        counts = {}
        for c in self.boxes.cls.numpy():
            counts[int(c)] = counts.get(int(c), 0) + 1
        return "".join("%d %s%s, " % (counts[c], self._name(c), "s" if counts[c] > 1 else "")
                       for c in sorted(counts))

    def _colors(self):
        palette = [
            (56, 56, 255), (151, 157, 255), (31, 112, 255), (31, 178, 255),
            (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
            (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
            (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132),
            (133, 0, 82), (255, 56, 203), (200, 149, 255), (124, 195, 255),
        ]
        out = {}
        for c in np.unique(self.boxes.cls.numpy()):
            out[int(c)] = palette[int(c) % len(palette)]
        return out

    def plot(self, labels=True, conf=True, line_width=2):
        import cv2
        img = np.asarray(self.orig_img).copy()
        colors = self._colors()
        if self.masks is not None and len(self.masks):
            h, w = img.shape[:2]
            for i in range(len(self.masks)):
                m = self.masks._a[i]
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                sel = m > 0
                if not sel.any():
                    continue
                c = int(self.boxes._dets[i][5]) if i < len(self.boxes) else 0
                color = np.array(colors.get(c, (0, 255, 0)), dtype=np.float32)
                img[sel] = (img[sel].astype(np.float32) * 0.5 + color * 0.5).astype(np.uint8)
        for row in self.boxes._dets:
            x1, y1, x2, y2 = [int(round(v)) for v in row[:4]]
            c = int(row[5])
            color = colors.get(c, (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)
            if labels:
                text = self._name(c)
                if conf:
                    text = "%s %.2f" % (text, row[4])
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
                cv2.putText(img, text, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def save(self, filename=None):
        import cv2
        filename = filename or self.path or "results.jpg"
        cv2.imwrite(filename, self.plot())
        return filename

    def tojson(self, normalize=False):
        boxes = self.boxes.xyxyn.numpy() if normalize else self.boxes.xyxy.numpy()
        segs = self.masks.xyn if self.masks is not None and len(self.masks) else None
        out = []
        for i, det in enumerate(self.boxes._dets):
            c = int(det[5])
            box = boxes[i]
            item = {"name": self._name(c), "class": c, "confidence": float(det[4]),
                    "box": {"x1": float(box[0]), "y1": float(box[1]),
                            "x2": float(box[2]), "y2": float(box[3])}}
            if segs is not None and i < len(segs):
                item["segments"] = segs[i].tolist()
            out.append(item)
        return json.dumps(out)
