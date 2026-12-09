"""Interactive ChArUco camera calibration and board generator."""

import argparse
import os
import cv2
import numpy as np
from stim_core.calibration import (
    CameraIntrinsics,
    create_charuco_board,
    save_intrinsics,
)
from stim_core.sources import open_source


def generate_board(out_path: str) -> None:
    """Save a printable ChArUco calibration board PNG."""
    _, board = create_charuco_board()
    img = board.generateImage((1400, 1000), marginSize=40, borderBits=1)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, img)
    print(f"Saved ChArUco board to {out_path}")


def run_calibration(source_arg: str | int, out_json: str, width: int, height: int) -> None:
    """Capture ChArUco views interactively and save camera_intrinsics.json."""
    _, board = create_charuco_board()
    detector = cv2.aruco.CharucoDetector(board)
    src = open_source(source_arg, width, height, loop=False)

    all_corners: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    img_size = (width, height)

    print("Press SPACE to capture a ChArUco view (need >= 10), ENTER to calibrate, Q to quit.")
    try:
        while True:
            pkt = src.read()
            if pkt is None:
                cv2.waitKey(10)
                continue
            frame = pkt.frame
            img_size = (frame.shape[1], frame.shape[0])
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)

            vis = frame.copy()
            if charuco_corners is not None and charuco_ids is not None and len(charuco_ids) >= 6:
                cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids)

            cv2.putText(
                vis,
                f"Captured: {len(all_corners)} (SPACE=capture, ENTER=solve, Q=quit)",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
            cv2.imshow("ChArUco Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key == ord(" ") and charuco_corners is not None and charuco_ids is not None and len(charuco_ids) >= 6:
                all_corners.append(charuco_corners)
                all_ids.append(charuco_ids)
            elif key in (13, 10) and len(all_corners) >= 6:
                obj_pts, img_pts = [], []
                for cc, ci in zip(all_corners, all_ids):
                    o_pts, i_pts = board.matchImagePoints(cc, ci)
                    if len(o_pts) >= 6:
                        obj_pts.append(o_pts)
                        img_pts.append(i_pts)
                rms, k, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, img_size, None, None)
                intr = CameraIntrinsics(
                    K=k,
                    dist_coeffs=dist.ravel()[:5],
                    width=img_size[0],
                    height=img_size[1],
                )
                save_intrinsics(intr, out_json)
                print(f"Calibration RMS={rms:.4f}px -> saved {out_json}")
                break
    finally:
        src.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="ChArUco camera calibration")
    parser.add_argument("--generate-board", default=None, help="Generate board PNG and exit")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--out", default="camera_intrinsics.json", help="Output JSON path")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    if args.generate_board:
        generate_board(args.generate_board)
    else:
        run_calibration(args.source, args.out, args.width, args.height)


if __name__ == "__main__":
    main()
