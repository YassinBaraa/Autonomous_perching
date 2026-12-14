import glob
import subprocess
import time
import cv2
from sources.FrameSource import FrameSource
from sources.fisheye import ECON_CALIB_PATH, FisheyeUndistorter

# /dev/videoN numbering isn't guaranteed to survive a reboot/replug, but udev's
# by-id symlink is -- falls back to DEVICE_FALLBACK if no by-id match is found
# (e.g. the camera enumerated under a different serial number).
DEVICE_BY_ID_GLOB = "/dev/v4l/by-id/usb-e-con_systems_See3CAM_24CUG_3A10C5001F050900-video-index0"
DEVICE_FALLBACK = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
# 1280x720 is a native MJPG mode of this camera (1280x1080 is NOT -- the driver
# silently substitutes 1280x720 for it). Lag from frames queueing in V4L2 is
# prevented by CAP_PROP_BUFFERSIZE below, not by the FPS value.
FPS = 60
# Manual exposure in ms, or None = the camera's own auto-exposure. Auto has no ceiling and drops
# the frame rate in dim light (2026-12-08: 30 fps in the lab flights, 15 fps in a dark room), so a
# fixed 8 ms is used: 60 fps always. GAIN (1..40) is applied with a manual exposure only.
EXPOSURE_MS = 8.0
GAIN = 8
# Fisheye correction: 0 = crop to valid pixels, 1 = keep the whole field of view (black
# edges). Changing it changes the corrected image's fx/fy/cx/cy.
UNDISTORT_BALANCE = 0.0
# Frames are returned rotated 90 deg counter-clockwise (1280x720 -> 720x1280), not
# mirrored: the camera's own image is never mirrored (an image looks mirrored only when
# you look at it from in front of the lens, like a selfie). MIRROR flips left-right
# before the rotation; ROTATE is cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE
# or None. Both are done after the fisheye correction, which is calibrated on the
# unchanged image.
MIRROR = False
ROTATE = cv2.ROTATE_90_COUNTERCLOCKWISE
ROTATE_NAMES = {None: "none", cv2.ROTATE_90_CLOCKWISE: "90 deg CW",
                cv2.ROTATE_90_COUNTERCLOCKWISE: "90 deg CCW"}


def orient(frame):
    """Apply MIRROR, then ROTATE."""
    if MIRROR:
        frame = cv2.flip(frame, 1)
    if ROTATE is not None:
        frame = cv2.rotate(frame, ROTATE)
    return frame


def oriented_intrinsics(fx, fy, cx, cy, size):
    """Intrinsics after orient() of an image of `size` (width, height)."""
    width, height = size
    if MIRROR:  # pixel (x, y) moves to (width - 1 - x, y)
        cx = width - 1 - cx
    if ROTATE == cv2.ROTATE_90_CLOCKWISE:  # pixel (x, y) moves to (height - 1 - y, x)
        fx, fy, cx, cy = fy, fx, height - 1 - cy, cx
    elif ROTATE == cv2.ROTATE_90_COUNTERCLOCKWISE:  # pixel (x, y) moves to (y, width - 1 - x)
        fx, fy, cx, cy = fy, fx, cy, width - 1 - cx
    return fx, fy, cx, cy


def _resolve_device():
    matches = sorted(glob.glob(DEVICE_BY_ID_GLOB))
    if matches:
        return matches[0]
    print(f"[EconSource] No by-id match for {DEVICE_BY_ID_GLOB!r}, "
          f"falling back to device {DEVICE_FALLBACK!r}")
    return DEVICE_FALLBACK


def _v4l2_ctl(device, *controls):
    """Set UVC controls with v4l2-ctl (OpenCV's exposure mapping doesn't match this
    camera's menu: 0 = auto, 1 = manual). A failure is reported, not fatal."""
    if not isinstance(device, str):
        device = f"/dev/video{device}"
    cmd = ["v4l2-ctl", "-d", device] + [a for c in controls for a in ("-c", c)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        if r.returncode != 0:
            print(f"[EconSource] could not set {controls}: {(r.stderr or r.stdout).strip()}")
    except Exception as e:
        print(f"[EconSource] could not set {controls}: {e}")


class EconSource(FrameSource):
    """USB UVC camera driver for the e-con Systems See3CAM_24CUG.

    Standard UVC (USB Video Class) device (Realtek UC60 bridge chip, USB ID
    0bda:5805) -- driven entirely by the kernel's uvcvideo driver via
    V4L2/OpenCV, no vendor SDK needed. It exposes two /dev/videoN nodes:
    index0 is the actual capture node (used here), index1 is metadata-only.

    Confirmed via `v4l2-ctl -d <dev> --list-formats-ext` (UYVY and MJPG, both
    1280x720@60/120, 1920x1080@60, 1920x1200@55-60; MJPG also 1080p@120).
    MJPG is used since it keeps the USB bandwidth low and OpenCV decodes it
    natively. Sizes outside this list are silently replaced by the driver.

    read() returns fisheye-corrected frames once calibrate_camera.py has written
    its calibration file, then oriented (orient()). undistort=False,
    oriented=False give the raw frames.
    """

    def __init__(self, device=None, width=FRAME_WIDTH, height=FRAME_HEIGHT, fps=FPS, exposure_ms=EXPOSURE_MS,
                 undistort=True, oriented=True):
        self.oriented = oriented
        self.device = device if device is not None else _resolve_device()
        self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"[EconSource] Failed to open camera at {self.device!r}")

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        # Exposure: automatic if exposure_ms is None, else manual. No cap is applied here; the
        # camera's own range is 0..1000 ms (exposure_time_absolute, 0.1 ms units), and
        # anything above the frame period (16.7 ms at 60 fps) lowers the frame rate.
        # The setting is stored in the camera, so auto is set explicitly: a previous
        # manual value would otherwise persist across runs.
        if exposure_ms is None:
            _v4l2_ctl(self.device, "auto_exposure=0")
        else:
            _v4l2_ctl(self.device, "auto_exposure=1", f"exposure_time_absolute={int(round(exposure_ms * 10))}",
                      f"gain={GAIN}")
        # Keep V4L2's internal queue at 1 frame: the pipeline (detection +
        # tracking + recording) can't sustain the camera's native rate, and
        # without this the queue backs up silently -- read() keeps returning
        # the OLDEST buffered frame, so the reported target_point falls
        # further and further behind real time the longer a run goes (traced
        # live: growing lag from ~2s to over 20s within a single run). This
        # drops stale frames instead of processing them late.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (actual_w, actual_h) != (width, height):
            print(f"[EconSource] WARNING: requested {width}x{height} but camera "
                  f"gave {actual_w}x{actual_h} (not a supported mode)")
        print(f"[EconSource] Opened {self.device!r} at {actual_w}x{actual_h}")

        self.undistorter = self._load_undistorter((actual_w, actual_h)) if undistort else None
        # orient() applied to the correction tables once = correction and orientation in one remap
        self._maps = None
        if self.undistorter is not None and oriented:
            self._maps = [orient(m).copy() for m in self.undistorter.maps()]
        if self.undistorter is not None:
            intrinsics = self.undistorter.intrinsics()
            if oriented:
                intrinsics = oriented_intrinsics(*intrinsics, self.undistorter.size)
            print("[EconSource] Fisheye correction on: fx={:.1f} fy={:.1f} cx={:.1f} cy={:.1f}".format(*intrinsics))
        if oriented:
            print(f"[EconSource] Mirror: {MIRROR}, rotate: {ROTATE_NAMES[ROTATE]}")

    @staticmethod
    def _load_undistorter(size):
        """None (raw frames, with a warning) if there is no calibration for this size."""
        if not ECON_CALIB_PATH.exists():
            print(f"[EconSource] WARNING: no fisheye calibration ({ECON_CALIB_PATH}), frames are NOT corrected")
            return None
        try:
            undistorter = FisheyeUndistorter.load(ECON_CALIB_PATH, UNDISTORT_BALANCE)
        except ValueError as e:
            print(f"[EconSource] WARNING: {e}, frames are NOT corrected")
            return None
        if undistorter.size != size:
            print(f"[EconSource] WARNING: fisheye calibration is for {undistorter.size}, camera gives "
                  f"{size}, frames are NOT corrected")
            return None
        return undistorter

    def read(self):
        ret, frame = self.cap.read()
        # Grab time on this computer's monotonic clock, taken before any processing
        # and carried with the frame, so the UDP packet can report its "age".
        t_frame = time.monotonic()
        if not ret or frame is None:
            return False, None, None
        return True, self.process(frame), {"t_frame": t_frame}

    def process(self, frame):
        """What read() does to a captured frame: fisheye correction, then orient()."""
        if self._maps is not None:
            return cv2.remap(frame, *self._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if self.undistorter is not None:
            frame = self.undistorter(frame)
        if self.oriented:
            frame = orient(frame)
        return frame

    def release(self):
        self.cap.release()
