# STIM: 3D Mesh Scanner & Precision Rectangle Camera

Unified `uv`-managed monorepo with shared `stim_core` (`LatestFrameQueue`, `StageProfiler`, `FrameSource` replay, ChArUco camera calibration, `OneEuroFilter`, `AngleUnwrapper`, metric depth with RGB-guided upsampling, and sparse optical flow).

## Applications

### 1. 3D Mesh Scanner (`apps/mesh_scanner`)
```powershell
cd C:\STIM
.venv\Scripts\python.exe -m apps.mesh_scanner.main --profile profiles/fast_cpu.toml
```
- `M`: Cycle `both`, `outline`, `mesh`, `scan` (purple depth-warped grid + scan bar)
- `F`: Toggle MediaPipe 3D face mesh
- `E`: Export pruned, Taubin-smoothed `.obj` of largest object + open Open3D viewer
- `V` / `G`: Capture frames for multi-view TSDF fusion (`V`) and export `scans/tsdf_scan.obj` (`G`)
- `SPACE`: Snapshot mode (tiled YOLOE + SAM 2.1 + 3D mesh view); `3` toggles 2D/3D, `R` resets orbit
- `P`: Toggle stage latency profiler HUD (`p50`/`p95` ms + dropped frames)

### 2. Precision Rectangle & 3D OBB Camera (`apps/rect_camera`)
```powershell
cd C:\STIM
.venv\Scripts\python.exe -m apps.rect_camera.main --profile profiles/fast_cpu.toml
```
- `M`: Cycle `both`, `oriented`, `axis`, `3d_obb` (plane-aligned 3D wireframe prism with `W x H x D cm`)
- `D`: Toggle metric distance estimation
- `P`: Toggle stage latency profiler HUD

## Replay, Calibration & OpenVINO Export

- **Video/image replay**: `--source path/to/clip.mp4 --loop` or `--record out.mp4`
- **ChArUco calibration**:
  - `.venv\Scripts\python.exe scripts/calibrate_camera.py --generate-board board.png`
  - `.venv\Scripts\python.exe scripts/calibrate_camera.py --source 0 --out camera_intrinsics.json`
- **OpenVINO IR export**:
  - `.venv\Scripts\python.exe scripts/export_openvino.py`

## Tests

```powershell
.venv\Scripts\pytest.exe -v
```
