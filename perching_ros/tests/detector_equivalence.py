#!/usr/bin/env python3
"""Detector output on the first 300 frames of a video, to compare two environments.

    python3 detector_equivalence.py run <detection_pipeline dir> <model.hef> <video> <out.npz>
    python3 detector_equivalence.py compare <a.npz> <b.npz>
"""
import sys
import time

import numpy as np

sys.dont_write_bytecode = True


def run(pipeline_dir, hef, video, out):
    import cv2
    sys.path.insert(0, pipeline_dir)
    from detectors.HailoSegDetector import HailoSegDetector
    det = HailoSegDetector(hef_path=hef, conf=0.5)
    cap = cv2.VideoCapture(video)
    data, times = {}, []
    for i in range(300):
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        _, boxes, masks, scores, _ = det.predict(frame)
        times.append((time.perf_counter() - t) * 1000)
        data[f"b{i}"] = np.asarray(boxes, dtype=float).reshape(-1, 4)
        data[f"s{i}"] = np.asarray(scores, dtype=float).reshape(-1)
        data[f"m{i}"] = np.zeros(0) if masks is None else np.asarray(masks).astype(bool).sum((1, 2))
    det.release()
    np.savez(out, **data)
    print(f"frames={len(times)} detections={sum(len(data[f's{i}']) for i in range(len(times)))} "
          f"predict median={np.median(times):.1f} ms, p90={np.percentile(times, 90):.1f} ms")


def compare(path_a, path_b):
    a, b = np.load(path_a), np.load(path_b)
    n = len([k for k in a.files if k.startswith("s")])
    count_differs, box, score, mask = 0, 0.0, 0.0, 0.0
    for i in range(n):
        if len(a[f"s{i}"]) != len(b[f"s{i}"]):
            count_differs += 1
            continue
        if len(a[f"s{i}"]):
            box = max(box, np.abs(a[f"b{i}"] - b[f"b{i}"]).max())
            score = max(score, np.abs(a[f"s{i}"] - b[f"s{i}"]).max())
            mask = max(mask, np.abs(a[f"m{i}"] - b[f"m{i}"]).max())
    print(f"{n} frames: detection count differs on {count_differs}; largest difference "
          f"box {box:.2f} px, score {score:.4f}, mask area {mask:.0f} px")


if __name__ == "__main__":
    {"run": run, "compare": compare}[sys.argv[1]](*sys.argv[2:])
