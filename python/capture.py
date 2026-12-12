import numpy as np


class ScreenCapture:
    def __init__(self, output_idx=0):
        self._camera = None
        self._sct = None
        try:
            import dxcam
            self._camera = dxcam.create(output_idx=output_idx, output_color="BGR")
        except Exception:
            self._camera = None
        if self._camera is None:
            import mss
            self._sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()

    @property
    def backend(self):
        return "dxcam" if self._camera is not None else "mss"

    def grab(self, start=None, end=None):
        region = None
        if start is not None and end is not None:
            region = (int(start[0]), int(start[1]), int(end[0]), int(end[1]))
        if self._camera is not None:
            if region is not None:
                return self._camera.grab(region=region, new_frame_only=False)
            return self._camera.grab(new_frame_only=False)
        import cv2
        if region is not None:
            left, top, right, bottom = region
            monitor = {"left": left, "top": top, "width": right - left, "height": bottom - top}
        else:
            monitor = self._sct.monitors[1]
        frame = np.array(self._sct.grab(monitor))
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def close(self):
        if self._camera is not None:
            self._camera.release()
            self._camera = None
        if self._sct is not None:
            self._sct.close()
            self._sct = None
