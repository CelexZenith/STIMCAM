# STIM: 3D Mesh Scanner & Precision Rectangle / CAD Camera

STIM is a `uv`-managed 3D vision and spatial-scanning monorepo built on a shared `stim_core` pipeline:
- **Real-time Open-Vocabulary Segmentation & Tracking:** YOLOE / YOLO26 segmentation with `TrackMemory` hysteresis, optical-flow coasting, confidence-weighted label voting, and `OneEuroFilter` + `AngleUnwrapper` temporal smoothing.
- **Metric Depth & Geometry Repair:** Depth Anything V2 Metric with RGB-guided upsampling (`guidedFilter`), mirror/glass/window RANSAC plane depth inpainting (`stim_core/depth_repair.py`), normal-guided depth refinement (`stim_core/normal_refine.py`), and markerless auto-scale calibration via Face IPD or A4 paper (`stim_core/auto_scale.py`).
- **Phone IMU Fusion & 3D Orientation:** Live UDP/WebSocket accelerometer + gyroscope fusion (`stim_core/imu_stream.py`) for gravity lock and gyro homography box pre-warping, plus async canonical 3D object orientation (`stim_core/orient3d.py`).
- **Scene Graph & Pro-CAD Bridges:** Persistent 3D `SceneGraph` with spatial relations (`ON`, `UNDER`, `NEXT_TO`, `NEAR`) and Room-Diff Watchdog, Rerun 3D telemetry (`stim_core/rerun_logger.py`), UV-baked `.glb`/`.usdz` export (`apps/mesh_scanner/bake3d.py`), parametric `.step` export (`stim_core/cad_export.py`), and a live Blender/FreeCAD TCP bridge (`stim_core/cad_bridge.py`).

---

## Applications & Commands

### 1. Precision Rectangle & 3D OBB Camera (`apps/rect_camera`)
Standard live identifier + 3D oriented bounding boxes (no Rerun graphs):
```powershell
cd C:\STIM
.\.venv\Scripts\python.exe -m apps.rect_camera.main --profile profiles/fast_cpu.toml --source 1
```

**Best-results command** (Phone camera + Phone IMU stabilization + Live Blender/FreeCAD CAD bridge + Rerun 3D viewer):
```powershell
.\.venv\Scripts\python.exe -m apps.rect_camera.main --profile profiles/precision_snapshot.toml --source 1 --imu udp://0.0.0.0:5555 --cad-bridge 9876 --rerun
```

**Controls:**
- `M`: Cycle `both`, `oriented`, `axis`, `3d_obb` (plane-aligned 3D wireframe prism with `W x H x D cm`, canonical front arrow, and local `XYZ` gizmo)
- `D`: Toggle metric distance estimation
- `SPACE`: Snapshot mode (high-res tiled YOLOE + SAM 2.1 + synchronous depth)
- `P`: Toggle stage latency profiler HUD (`p50`/`p95` ms + dropped frames)

**Live Rectangle & Metric Distance Output (via DroidCam):**

| Room & Furniture | Person & Glasses | Bunk Bed, Chair & Desk |
| :---: | :---: | :---: |
| ![Room rectangle detection](assets/rect_demo_room.jpg) | ![Person and glasses rectangle detection](assets/rect_demo_person.jpg) | ![Bed and desk rectangle detection](assets/rect_demo_bed_desk.jpg) |

### 2. 3D Mesh Scanner (`apps/mesh_scanner`)
Standard live mesh scanner (no Rerun graphs):
```powershell
cd C:\STIM
.\.venv\Scripts\python.exe -m apps.mesh_scanner.main --profile profiles/fast_cpu.toml --source 1
```

**Best-results command** (Phone camera + Phone IMU stabilization + High-precision snapshot profile):
```powershell
.\.venv\Scripts\python.exe -m apps.mesh_scanner.main --profile profiles/precision_snapshot.toml --source 1 --imu udp://0.0.0.0:5555
```

**Controls:**
- `M`: Cycle `both`, `outline`, `mesh`, `scan` (depth-warped grid + scan bar)
- `F`: Toggle MediaPipe 3D face mesh
- `E`: Export pruned, Taubin-smoothed `.obj`, UV-baked `.glb` + `.usdz` (`scans/scan_baked.*`), and parametric `.step` (`scans/scan.step`) of the largest object + open Open3D viewer
- `V` / `G`: Capture frames for multi-view TSDF fusion (`V`) and export `scans/tsdf_scan.obj` (`G`)
- `SPACE`: Snapshot mode (tiled YOLOE + SAM 2.1 + 3D mesh view); `3` toggles 2D/3D, `R` resets orbit
- `P`: Toggle stage latency profiler HUD

**Live Mesh Scanner Output (via DroidCam):**

| Person & Glasses | Workspace & Desk | Full Room Objects |
| :---: | :---: | :---: |
| ![Person and glasses mesh](assets/mesh_demo_person.jpg) | ![Workspace mesh](assets/mesh_demo_workspace.jpg) | ![Room objects mesh](assets/mesh_demo_room.jpg) |

---

## Using Your Phone / DroidCam for Better Results

STIM works with **DroidCam** (virtual webcam) or **IP Webcam** (HTTP/RTSP stream) out of the box, and includes specific protections against virtual-camera artifacts (such as avoiding `CAP_PROP_FRAME_WIDTH` overrides on non-zero indices so MSMF doesn't produce green frames).

### 1. Find Your Phone Camera Source
- **DroidCam (USB or Wi-Fi):** Usually appears as `--source 1` on laptops with a built-in webcam (`0`), or `--source 2` if you have another virtual camera. If `--source 1` fails or shows the wrong feed, try `0` or `2`.
- **IP Webcam (Android):** Pass the MJPEG stream URL directly:
  ```powershell
  .\.venv\Scripts\python.exe -m apps.rect_camera.main --source http://<PHONE_IP>:8080/video
  ```
- **Prefer USB over Wi-Fi** in DroidCam when possible to minimize frame latency and compression blockiness on object edges.

### 2. Lock Zoom, Focus & Exposure on Your Phone
- **Keep Zoom at `1.0x`:** Never pinch-zoom or switch to ultrawide/telephoto mid-session—changing focal length invalidates `fx`/`fy` and distorts 3D OBB dimensions.
- **Lock Focus & Auto-Exposure (AE/AF Lock):** In DroidCam or your camera app, lock focus and exposure before scanning so depth estimates don't "breathe" as you pan across bright windows or dark furniture.
- **Use Landscape Orientation** to match STIM's default `640x480` / `4:3` or `16:9` aspect ratio cleanly.

### 3. Stream Phone IMU for Gravity Lock & Fast Panning (`--imu`)
Your phone's accelerometer and gyroscope eliminate track drops during handheld panning and keep exported CAD geometry upright:
1. Install **HyperIMU** (UDP, works out of the box) or **SensorServer** (WebSocket, requires `pip install websockets`) on your Android phone.
2. Enable **Accelerometer** + **Gyroscope** streaming (50–100 Hz) targeting your PC's local IP on port `5555`.
3. Launch either app with `--imu udp://0.0.0.0:5555` (or `ws://<PHONE_IP>:8080/sensor/connect`).

### 4. Improve Metric Scale Accuracy
- **Quick / Markerless (Automatic):** With `auto_scale_enabled = true` (default), point the camera briefly at a standard **A4 sheet of paper** (`210 x 297 mm`) in the scene so `AutoScaleCalibrator` locks the metric depth scale automatically.
- **Highest Precision (One-Time ChArUco Calibration):** Run `calibrate_camera.py` once while streaming from DroidCam at your target resolution/zoom (`1.0x`) to save `camera_intrinsics.json`:
  ```powershell
  .\.venv\Scripts\python.exe scripts/calibrate_camera.py --generate-board board.png
  .\.venv\Scripts\python.exe scripts/calibrate_camera.py --source 1 --out camera_intrinsics.json
  ```

---

## Profiles, Replay, Rerun & OpenVINO

- **Profiles:**
  - `profiles/fast_cpu.toml` — Low-latency CPU defaults
  - `profiles/precision_snapshot.toml` — Higher-resolution inference for snapshots & CAD export
  - `profiles/indoor_coco.toml` — Indoor COCO class preset
- **Video/Image Replay & Recording:**
  - `--source path/to/clip.mp4 --loop` or `--record out.mp4`
- **Rerun 3D Telemetry (optional):**
  - Add `--rerun` for live 3D viewer streaming, or `--rrd scans/session.rrd` to save a recording.
- **OpenVINO IR Export (faster local CPU/iGPU inference):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/export_openvino.py
  ```

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
