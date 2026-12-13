# yolo26-engine

A from-scratch Vulkan compute inference engine for **YOLO26** (n / s / m), written in C + GLSL.
It loads an `.onnx` file directly, runs static shape inference, lowers the graph to engine ops and
repacks the weights in memory — no export or conversion step. Fixed 640×640 input, FP16 weights with
FP32 accumulation.

## Install

```
pip install yolo26vk
```

Windows x86_64 wheels bundle the engine DLL and shaders; only GPU Vulkan drivers are required.
Models are supplied by you as `.onnx` files.

## Requirements

- Windows, MinGW gcc, GNU make
- Vulkan SDK (`VULKAN_SDK` set; glslangValidator on PATH under it)
- A Vulkan 1.1 device (developed on an RX 580)

## Build

```
set VULKAN_SDK=D:\VulkanSDK\1.4.350.0
make
```

Builds `bin/shader/*.spv`, `bin/test.exe` and `bin/yolo26.dll`.

## Run

```
bin\test.exe model\small.onnx --shader bin\shader --bench 200
```

Options: `--bench N`, `--timing`, `--input <raw.f32>`, `--dump <prefix>`, `--dump-tensor <name>`,
`--dump-proto <name>`, `--dump-plan <file>`, `--meminfo`.

## Python

```
tools\export\.venv\Scripts\python.exe python\bench.py --runs 100
```

```python
from yolo26vk import Detector

det = Detector("model/small.onnx")        # DLL + shaders resolved from constants
results = det(image, conf=0.25)           # callable like ultralytics YOLO; list of Results
r = results[0]
r.boxes.xyxy.cpu().numpy()                # [N, 4] boxes in original image pixels
r.boxes.conf.cpu().numpy()                # [N] confidences
r.boxes.cls.cpu().numpy()                 # [N] class ids
r.names                                   # {0: 'scrap', 1: 'player', ...} from the ONNX metadata
r.plot()                                  # annotated image (needs opencv)
```

`detect`/`__call__` accept a PIL image or a numpy array. Numpy color input is assumed to be in OpenCV
BGR order (like ultralytics): `[H, W, 3]` BGR or `[H, W, 4]` BGRA (alpha dropped) are flipped to RGB;
`[H, W]` grayscale is replicated to 3 channels. uint8 or float, 0-255 or 0-1. `conf` filters detections
below the threshold. `infer_chw(chw)` skips preprocessing and returns the raw `[N, 6]` array
(`x1, y1, x2, y2, score, cls`) in 640-space.

`Detector` also accepts a `.pt` file: it exports to ONNX once (via `ultralytics`, cached at
`<pt_dir>/_engine/<name>.onnx`, regenerated when the `.pt` is newer) and then loads that. This needs
`ultralytics` installed; without it you get a clear error telling you to export first. The engine DLL
itself only reads ONNX.

## Segmentation

Instance-segmentation models (`yolo26*-seg`) work through the same `Detector`. The prototype branch is
compiled into the graph and the mask kernels run on the GPU, so `Results.masks` is populated:

```python
det = Detector("model/foxhole-road-seg.pt")
r = det(image, conf=0.25)[0]
det.task                                  # 'segment'
det.mask_channels                         # 32 mask coefficients
r.masks.data.cpu().numpy()                # uint8 [N, 640, 640], 0/1, letterbox space
r.masks.xy                                # list of [K, 2] contours in original pixels
r.masks.xyn                               # list of [K, 2] normalized contours
r.plot()                                  # masks blended under the boxes
```

Detection models keep `task == 'detect'` and `r.masks is None`; the detect code path is unchanged.

Masks are decoded exactly like ultralytics: `coefficients @ prototypes`, 160→640 bilinear upsample,
threshold at 0, then cropped to each box. Boxes and masks are produced by the same top-300 head, so
they always correspond.

Two limits worth knowing:

- `masks.data` is always **640x640** because the engine letterboxes to a square 640x640 canvas.
  Ultralytics may use a rectangular canvas (e.g. 384x640) when `LetterBox(auto=True)` shrinks the
  padding; scores can differ slightly between the two, and for a model close to the `conf` threshold
  you may want to lower `conf`.
- At most `det.max_masks` (32) masks are rendered per frame. Detections are sorted by score, so only
  very cluttered frames are affected; detections beyond the cap are dropped from the result.

## Screen recording

`python/record_video.py` (engine) and `python/record_video_ultralytics.py` (ultralytics) capture the
screen and write an annotated `.mp4` to `videos/`. Press **f2** to start/stop. Both use DXGI Desktop
Duplication via `dxcam` (mss fallback) and overlay `FPS | grab | detect | encode` times.

`python/record_video_seg.py` (engine) and `python/record_video_seg_ultralytics.py` (ultralytics) do the
same for segmentation models, drawing masks and adding a `masks N` counter to the overlay.

```
python record_video.py
python record_video_seg.py
tools\ultralytics\.venv\Scripts\python.exe record_video_ultralytics.py
tools\ultralytics\.venv\Scripts\python.exe record_video_seg_ultralytics.py
```

`capture.ScreenCapture(output_idx=0)` captures the full monitor by default; pass `start`/`end` pixel
tuples to `grab()` to crop, e.g. `cap.grab(start=(0, 0), end=(1000, 800))` grabs a 1000×800 region.

## Performance (RX 580, 640×640, batch 1)

| Model | Per-frame | FPS |
|---|---|---|
| YOLO26n | 11.3 ms | 88.8 |
| YOLO26s | 24.4 ms | 41.0 |
| YOLO26m | 59.6 ms | 16.8 |

Segmentation adds the prototype branch plus the two mask kernels, which costs roughly the same as the
detection graph of the same size again; the masks themselves are only computed when `detect` runs on a
segmentation model.

## Cooperative matrix (automatic)

When the device exposes `VK_KHR_cooperative_matrix` with an FP16 16×16×16 subgroup-scope property
(A/B `FLOAT16`, C/result `FLOAT32`), 1×1 and 3×3 convolutions and `ConvTranspose` are lowered to
`CONV1x1-COOP-Q16` / `CONV3x3-COOP-Q16`. These are FP16 tensor-core GEMMs with FP32 accumulation;
the stem (im2col) and attention GEMMs keep their existing kernels.

Detection and feature enabling happen at device creation, and the compiler picks the coop variants
automatically. Unsupported devices keep the original Q16 path. Set `YOLO_NO_COOPMAT=1` to force the
fallback. On the Radeon 860M (subgroup 64), the custom Foxhole model runs about 24–25 ms/frame with
coop versus 37–38 ms without.

## Layout

- `pyproject.toml`, `python/package.py` — wheel packaging (`python\package.py` rebuilds `dist\*.whl`)
- `src/onnx.c` — ONNX protobuf reader
- `src/compile.c` — shape inference, graph lowering, weight repacking
- `src/graph.c` — Vulkan resources and execution
- `src/yolo.c` — C-ABI DLL (`yolo_open` / `yolo_infer` / `yolo_close`, plus
  `yolo_task` / `yolo_mask_info` / `yolo_infer_seg` / `yolo_read_masks` for segmentation)
- `src/decode.c` — CPU top-300 decode
- `shader/` — GLSL compute kernels (`Conv/`, `Utility/`, `Attention/`, `Mask/`)
- `python/yolo26vk` — ctypes wrapper
- `python/capture.py` — dxcam/mss screen capture
- `tools/export/` — validation and benchmarking scripts

See `SUMMARY.md` for the full write-up.
