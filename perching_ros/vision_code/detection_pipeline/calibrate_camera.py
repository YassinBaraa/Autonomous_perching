#!/usr/bin/env python3
"""
Fisheye calibration of the e-con See3CAM_24CUG + live check of the correction.

    python calibrate_camera.py capture     # grab checkerboard frames (SPACE = save, Q = quit)
    python calibrate_camera.py calibrate   # solve K, D -> config/econ_fisheye.npz
    python calibrate_camera.py undistort   # live corrected view ([ / ] = less/more crop, Q = quit)

Once config/econ_fisheye.npz exists, EconSource corrects every frame it returns.
capture and undistort need a display.

Take 20-40 shots: vary distance and tilt, and put the board in every part of the
frame, especially the edges and corners, where the fisheye is strongest.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from sources.EconSource import EconSource, UNDISTORT_BALANCE, orient, oriented_intrinsics
from sources.fisheye import ECON_CALIB_PATH, FisheyeUndistorter

# ---- EDIT THESE -------------------------------------------------------------
CB = (10, 7)       # INNER corners (cols, rows). calib.io 11x8-square board -> 10x7
SQUARE = 0.015     # square size in meters (15 mm). Measure your print & adjust if needed
# -----------------------------------------------------------------------------

IMG_DIR = _HERE / "calib_imgs"
MIN_IMAGES = 10
FIND_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE


def _label(img, text, color=(0, 255, 0)):
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def capture():
    IMG_DIR.mkdir(exist_ok=True)
    # Continue after the highest number, so deleting bad shots never causes an overwrite.
    n = max((int(p.stem) for p in IMG_DIR.glob("*.png") if p.stem.isdigit()), default=-1) + 1
    source = EconSource(undistort=False, oriented=False)  # calibration needs the raw frames
    try:
        while True:
            ok, frame, _ = source.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, CB, FIND_FLAGS | cv2.CALIB_CB_FAST_CHECK)
            show = frame.copy()
            if found:
                cv2.drawChessboardCorners(show, CB, corners, found)
            saved = len(list(IMG_DIR.glob("*.png")))
            _label(show, f"saved {saved} | SPACE save | Q quit", (0, 255, 0) if found else (0, 0, 255))
            cv2.imshow("capture", show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and found:
                cv2.imwrite(str(IMG_DIR / f"{n:03d}.png"), frame)
                n += 1
            elif key == ord("q"):
                break
    finally:
        source.release()
        cv2.destroyAllWindows()


def calibrate():
    objp = np.zeros((1, CB[0] * CB[1], 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:CB[0], 0:CB[1]].T.reshape(-1, 2) * SQUARE
    sub = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)

    objpts, imgpts, names, size = [], [], [], None
    for p in sorted(IMG_DIR.glob("*.png")):
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if size is not None and gray.shape[::-1] != size:
            sys.exit(f"{p.name} is {gray.shape[::-1]}, others are {size}: don't mix resolutions")
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, CB, FIND_FLAGS)
        if not found:
            print("skip (no board):", p.name)
            continue
        corners = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), sub)
        objpts.append(objp)
        imgpts.append(corners.reshape(1, -1, 2))
        names.append(p.name)

    if len(objpts) < MIN_IMAGES:
        sys.exit(f"only {len(objpts)} usable images in {IMG_DIR} (need >= {MIN_IMAGES}); run 'capture' first")

    print(f"using {len(objpts)} images, size {size}")
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objpts, imgpts, size, np.zeros((3, 3)), np.zeros((4, 1)), flags=flags, criteria=crit)

    # per-image error so you can delete bad shots and re-run
    for name, o, i, r, t in zip(names, objpts, imgpts, rvecs, tvecs):
        proj, _ = cv2.fisheye.projectPoints(o, r, t, K, D)
        err = np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2)))
        print(f"  {err:5.2f} px  {name}{'   <-- consider deleting' if err > 1.0 else ''}")

    print(f"\nRMS = {rms:.3f} px  (aim for < 0.5)\nK =\n{K}\nD = {D.ravel()}")
    try:
        und = FisheyeUndistorter(K, D, size, UNDISTORT_BALANCE)
    except ValueError as e:
        sys.exit(f"NOT saved: {e}")
    np.savez(ECON_CALIB_PATH, K=K, D=D, size=np.array(size))
    print("saved", ECON_CALIB_PATH)
    _print_intrinsics(und, UNDISTORT_BALANCE)


def _print_intrinsics(und, balance):
    """The values for the IBVS side: it sees corrected frames, so new_K and no distortion."""
    print(f"\nCorrected image at balance {balance:.1f} -- for camera: in ibvs_perching's ibvs_params_rw.yaml:")
    intrinsics = oriented_intrinsics(*und.intrinsics(), und.size)
    for name, value in zip(("fx", "fy", "cx", "cy"), intrinsics):
        print(f"  {name}: {value:.1f}")


def undistort():
    if not ECON_CALIB_PATH.exists():
        sys.exit(f"{ECON_CALIB_PATH} not found; run 'calibrate' first")
    balance = UNDISTORT_BALANCE
    und = FisheyeUndistorter.load(ECON_CALIB_PATH, balance)
    source = EconSource(undistort=False, oriented=False)
    try:
        while True:
            ok, frame, _ = source.read()
            if not ok:
                break
            out = und(frame)
            out = orient(out)
            _label(out, f"balance {balance:.1f}  [ / ]  Q quit")
            cv2.imshow("undistorted", out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("["), ord("]")):
                step = 0.1 if key == ord("]") else -0.1
                balance = round(min(1.0, max(0.0, balance + step)), 1)
                und = FisheyeUndistorter.load(ECON_CALIB_PATH, balance)
            elif key == ord("q"):
                break
    finally:
        source.release()
        cv2.destroyAllWindows()
    _print_intrinsics(und, balance)
    if balance != UNDISTORT_BALANCE:
        print(f"To use this in the pipeline, set UNDISTORT_BALANCE = {balance} in sources/EconSource.py")


if __name__ == "__main__":
    commands = {"capture": capture, "calibrate": calibrate, "undistort": undistort}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=commands, nargs="?", default="capture")
    commands[parser.parse_args().command]()
