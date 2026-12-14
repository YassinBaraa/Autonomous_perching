#!/usr/bin/env python3
"""Run the unchanged main_record loop on a recording and keep its per-frame data.

    python3 replay.py <code root> <video.mp4> <out.jsonl> [branch|aruco]

<code root> holds UDP_client, ibvs and detection_pipeline. Nothing is sent over the network (the
UDP socket is replaced), no controller is followed, and the run's videos go to a temporary folder.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

root, video, out = (str(Path(a).resolve()) for a in sys.argv[1:4])
os.environ["DISPLAY"] = os.environ["WAYLAND_DISPLAY"] = ""
os.environ.pop("LIVE_VIEW", None)
sys.dont_write_bytecode = True   # the code root may be read-only, and stays untouched

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import py38_compat
py38_compat.install(root)
sys.path.insert(0, os.path.join(root, "UDP_client"))
import main_record
import pipeline_factory
pipeline_factory.SOURCE_TYPE, pipeline_factory.MP4_PATH = "mp4", video
if len(sys.argv) > 4:
    pipeline_factory.DETECTION_MODE = sys.argv[4]


class NoNetwork:
    def sendto(self, payload, addr):
        pass

    def close(self):
        pass


class Sender(main_record.UDPSender):
    def __init__(self):
        super().__init__()
        self._sock.close()
        self._sock = NoNetwork()


class NoController:
    topic, state = "(replay)", None


tmp = Path(tempfile.mkdtemp(prefix="replay_"))
main_record.UDPSender, main_record.ControllerState, main_record.RECORDINGS_DIR = Sender, NoController, tmp
try:
    main_record.main()
    shutil.copy(next(tmp.glob("*_overlay.jsonl")), out)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
