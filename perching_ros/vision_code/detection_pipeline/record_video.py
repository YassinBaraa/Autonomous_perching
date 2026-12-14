"""Record raw frames from the configured source to an MP4 for offline testing.

Usage:
    python record_video.py                     # record until 'q' / Ctrl+C
    python record_video.py --duration 30       # stop after 30 s
    python record_video.py --no-preview        # headless (e.g. over SSH)
    python record_video.py --config my.yaml    # other config file

The e-con camera is saved raw while recording (full 60 fps) and converted to the
corrected MP4 after you stop.

The source type comes from `source.type` in the config (PIPELINE_SOURCE_TYPE
env var overrides it). Output goes to recordings/<source>_<timestamp>.mp4 and
can be played back through the pipeline with source.type: "mp4".
"""
import argparse
import signal
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from config import ConfigManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUT_DIR = _HERE / "recordings"
# Frames buffered before opening the writer, so the file's fps matches the
# rate the source actually delivers instead of the nominal one.
FPS_PROBE_FRAMES = 30


def make_source(cfg):
    """Build the frame source named by source.type. Imports are lazy so a
    missing optional dependency (picamera2, serial) only matters if used."""
    source_type = cfg.get("source.type")
    if source_type == "econ":
        from sources.EconSource import EconSource
        return EconSource(
            width=cfg.get("econ.resolution_width", 1280),
            height=cfg.get("econ.resolution_height", 720),
            fps=cfg.get("econ.fps", 60),
            exposure_ms=cfg.get("econ.exposure_ms"),
        )
    if source_type == "dsj":
        from sources.DSJSource import DSJSource
        return DSJSource(
            width=cfg.get("dsj.resolution_width", 1280),
            height=cfg.get("dsj.resolution_height", 720),
            fps=cfg.get("dsj.fps", 30),
        )
    if source_type == "mp4":
        from sources.MP4Source import MP4Source
        return MP4Source(str(_HERE / cfg.get("source.video_path")))
    if source_type == "camera":
        from sources.CameraSource import CameraSource
        return CameraSource()
    if source_type == "nicla":
        from sources.NiclaSource import NiclaSource
        return NiclaSource(port=cfg.get("source.nicla_serial_port", "/dev/ttyACM0"))
    raise ValueError(f"Unknown source.type {source_type!r}")


def record_econ(source, out_path, duration, preview):
    """e-con at the full camera rate: save its JPEG frames undecoded while recording, then
    correct and orient them (as EconSource.read() does) into the MP4 after stopping.

    Doing that live is too slow for 60 fps (about 29 fps on the Pi 5).
    """
    from sources.EconSource import orient

    raw_path = out_path.with_suffix(".mjpeg")
    source.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # read() now gives the JPEG bytes
    source.cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)   # ride out short disk stalls without drops

    sizes = []  # bytes of each JPEG, to split the raw file back into exactly these frames
    first, last = None, None
    start = time.monotonic()
    with open(raw_path, "wb") as raw:
        try:
            while duration is None or time.monotonic() - start < duration:
                ok, jpeg = source.cap.read()
                if not ok:
                    logger.info("Source ended")
                    break
                last = time.monotonic()
                first = first or last
                sizes.append(raw.write(jpeg.tobytes()))
                # Preview is oriented but not fisheye-corrected, and only every 6th frame at
                # half size, to leave time for capture
                if preview and len(sizes) % 6 == 0:
                    cv2.imshow("Recording", orient(cv2.imdecode(jpeg, cv2.IMREAD_REDUCED_COLOR_2)))
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logger.info("User quit")
                        break
        except KeyboardInterrupt:
            logger.info("Stopped by user")
        finally:
            source.release()
            if preview:
                cv2.destroyAllWindows()

    count = len(sizes)
    if count < 2:
        logger.warning(f"Only {count} frame(s) captured, no MP4 written")
        return
    fps = (count - 1) / (last - first)
    logger.info(f"Captured {count} frames at {fps:.1f} fps. Converting to MP4, please wait "
                f"(raw frames stay in {raw_path} until it finishes)")
    # A second Ctrl+C here used to cut the MP4 off after a few frames
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    writer = None
    written = 0
    with open(raw_path, "rb") as raw:
        for size in sizes:
            frame = cv2.imdecode(np.frombuffer(raw.read(size), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:  # damaged JPEG from the camera
                continue
            frame = source.process(frame)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
            writer.write(frame)
            written += 1
            if written % 200 == 0:
                logger.info(f"Converted {written}/{count} frames")
    if writer is not None:
        writer.release()
    if written != count:
        logger.warning(f"Converted only {written} of {count} frames, keeping {raw_path}")
    else:
        raw_path.unlink()
    logger.info(f"Saved {written} frames ({fps:.1f} fps) -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Path to YAML config (default: config/default_config.yaml)")
    parser.add_argument("--duration", type=float, default=None, help="Stop after this many seconds")
    parser.add_argument("--no-preview", action="store_true", help="Don't open a preview window")
    parser.add_argument("--output", default=None, help="Output .mp4 path (default: recordings/<source>_<timestamp>.mp4)")
    args = parser.parse_args()

    # A kill (SIGTERM, closed terminal = SIGHUP) skips the finally block, so the
    # mp4 is never finalized (no moov atom) and can't be played. Turn those
    # signals into the same clean stop as Ctrl+C.
    def _stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)

    cfg = ConfigManager(args.config)
    source_type = cfg.get("source.type")
    source = make_source(cfg)

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = OUT_DIR / f"{source_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preview = not args.no_preview and bool(os.environ.get("DISPLAY"))
    if not args.no_preview and not preview:
        logger.info("No DISPLAY found, recording without preview")

    logger.info(f"Recording from {source_type!r} -> {out_path}  (stop with 'q' or Ctrl+C)")

    if source_type == "econ":
        record_econ(source, out_path, args.duration, preview)
        return

    # A file source is read as fast as possible, so measuring would give a
    # meaningless rate -- use the file's own fps. Live sources get measured.
    fixed_fps = source.cap.get(cv2.CAP_PROP_FPS) if source_type == "mp4" else None
    probe_frames = 1 if fixed_fps else FPS_PROBE_FRAMES

    writer = None
    probe = []
    frame_count = 0
    fps = None
    start = time.monotonic()
    try:
        while True:
            # Sources disagree on arity (MP4Source: ok, frame; DSJSource: ok, frame, extra)
            ok, frame = source.read()[:2]
            if not ok:
                logger.info("Source ended")
                break

            if writer is None:
                probe.append(frame)
                if len(probe) >= probe_frames:
                    fps = fixed_fps or len(probe) / (time.monotonic() - start)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    logger.info(f"Measured {fps:.1f} fps at {w}x{h}, writer opened")
                    for f in probe:
                        writer.write(f)
                    probe = []
            else:
                writer.write(frame)
            frame_count += 1

            if preview:
                cv2.imshow("Recording", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("User quit")
                    break

            if args.duration is not None and time.monotonic() - start >= args.duration:
                logger.info(f"Reached {args.duration:.0f} s")
                break

            if frame_count % 100 == 0:
                logger.info(f"{frame_count} frames")
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    finally:
        # Short recording that never filled the probe buffer: flush it anyway.
        if writer is None and probe:
            fps = fixed_fps or len(probe) / max(time.monotonic() - start, 1e-6)
            h, w = probe[0].shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
            for f in probe:
                writer.write(f)
        if writer is not None:
            writer.release()
        source.release()
        if preview:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - start
    if frame_count:
        logger.info(f"Saved {frame_count} frames ({elapsed:.1f} s, {fps:.1f} fps) -> {out_path}")
    else:
        logger.warning("No frames captured, nothing saved")


if __name__ == "__main__":
    main()
