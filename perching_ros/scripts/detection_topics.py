"""The vision's internal data as ROS topics, read from the unchanged vision code.

Every camera frame:
  detection/cam/compressed             the camera image the vision works on
  detection/status                     JSON: point, lock state, rate, width, events, ...
                                       (the same values as the run's _overlay.jsonl)
Only while the detector runs (searching; it is paused while a branch is tracked):
  detection/overlay/compressed         mask, skeleton and candidates drawn on the image
  detection/mask/compressed            branch mask, black/white
  detection/skeleton/compressed        branch centre lines, black/white
  detection/heatmap/compressed         distance to the branch edge, coloured (red = thickest)
  detection/candidates                 JSON: boxes, candidates with scores, rejected ones and why
  detection/best_candidate             geometry_msgs/PointStamped: x, y [px], z = score

Images are encoded in their own thread, at most ~image_rate per second, and only for topics that
somebody listens to ("rosbag record -a" listens to all of them).
"""
import json
import sys
import threading
import time

import cv2
import numpy as np
import rospy
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

IMAGES = ("cam", "overlay", "mask", "skeleton", "heatmap")


def _plain(value):
    """numpy values for json"""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def _stamp(t_frame):
    """ROS time of a frame grabbed at time.monotonic() = t_frame (now, if unknown)."""
    now = rospy.Time.now()
    return now if t_frame is None else now - rospy.Duration(max(0.0, time.monotonic() - t_frame))


class DetectionTopics:
    def __init__(self):
        self._period = 1.0 / float(rospy.get_param("~image_rate", 5.0))
        self._images = {n: rospy.Publisher(f"detection/{n}/compressed", CompressedImage, queue_size=1) for n in IMAGES}
        self._status = rospy.Publisher("detection/status", String, queue_size=10)
        self._candidates = rospy.Publisher("detection/candidates", String, queue_size=10)
        self._best = rospy.Publisher("detection/best_candidate", PointStamped, queue_size=10)
        self._latest = {}   # image topic -> (image, stamp): the newest one waiting to be encoded
        self._new = threading.Condition()
        threading.Thread(target=self._encode_loop, name="detection-topics", daemon=True).start()

    def attach(self, main_record):
        """Read along with the vision's main loop: wraps two of its functions, changes neither."""
        build, record = main_record.build_pipeline, main_record.frame_record

        def build_pipeline(*args, **kwargs):
            built = build(*args, **kwargs)
            module = sys.modules.get("postprocessing.scoring.CandidateVisualizer")
            if module is not None:   # branch mode: the detection's last stage sees all its results
                stage, run = module.CandidateVisualizer, module.CandidateVisualizer.run

                def run_and_publish(self_, ctx):
                    ctx = run(self_, ctx)
                    self._safely(self._detection, ctx)
                    return ctx
                stage.run = run_and_publish
            return built

        def frame_record(ctx, *args, **kwargs):
            rec = record(ctx, *args, **kwargs)
            self._safely(self._frame, ctx, rec)
            return rec

        main_record.build_pipeline, main_record.frame_record = build_pipeline, frame_record

    @staticmethod
    def _safely(function, *args):
        try:   # a topic must never stop the flight loop
            function(*args)
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"detection topics: {type(e).__name__}: {e}")

    def _frame(self, ctx, rec):
        self._status.publish(json.dumps(rec, default=_plain))
        self._offer({"cam": ctx.frame}, _stamp(ctx.t_frame))

    def _detection(self, ctx):
        stamp = _stamp((ctx.source_metadata or {}).get("t_frame"))
        boxes = [] if ctx.detections is None else ctx.detections
        scores = [] if ctx.confidences is None else ctx.confidences
        self._candidates.publish(json.dumps(dict(
            stamp=stamp.to_sec(),
            boxes=[dict(box=b, confidence=s) for b, s in zip(boxes, scores)],
            candidates=ctx.candidates or [], rejected=ctx.debug.get("rejected_candidates") or [],
            best=ctx.best_candidate), default=_plain))
        best = ctx.best_candidate
        if best is not None:
            msg = PointStamped()
            msg.header.stamp, msg.header.frame_id = stamp, "camera"
            msg.point.x, msg.point.y, msg.point.z = float(best["x"]), float(best["y"]), float(best["score"])
            self._best.publish(msg)
        empty = np.zeros(ctx.frame.shape[:2], np.uint8)   # nothing detected: black, not the last image
        pick = lambda image: empty if image is None else image
        self._offer({"overlay": ctx.debug.get("branch_score_image"), "mask": pick(ctx.binary_mask),
                     "skeleton": pick(ctx.skeleton), "heatmap": pick(ctx.distance_heatmap)}, stamp)

    def _offer(self, images, stamp):
        wanted = {n: (i, stamp) for n, i in images.items() if i is not None and self._images[n].get_num_connections()}
        if wanted:
            with self._new:
                self._latest.update(wanted)
                self._new.notify()

    def _encode_loop(self):
        while True:
            with self._new:
                self._new.wait_for(lambda: self._latest)
                batch, self._latest = self._latest, {}
            t0 = time.monotonic()
            for name, (image, stamp) in batch.items():
                self._safely(self._publish_image, name, image, stamp)
            time.sleep(max(0.0, self._period - (time.monotonic() - t0)))

    def _publish_image(self, name, image, stamp):
        if name == "heatmap":
            level = (image * 255).astype(np.uint8) if image.dtype != np.uint8 else image
            colour = cv2.applyColorMap(level, cv2.COLORMAP_JET)
            colour[level == 0] = 0
            image = colour
        kind = "png" if name in ("mask", "skeleton") else "jpeg"   # png: exact black/white
        options = [cv2.IMWRITE_PNG_COMPRESSION, 1] if kind == "png" else [cv2.IMWRITE_JPEG_QUALITY, 80]
        msg = CompressedImage(format=kind, data=cv2.imencode("." + kind, image, options)[1].tobytes())
        msg.header.stamp, msg.header.frame_id = stamp, "camera"
        self._images[name].publish(msg)
