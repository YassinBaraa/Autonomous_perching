#!/usr/bin/env python3
"""The vision's own main loop (main_record.py), unchanged, as a ROS node: the target point is
published instead of sent over UDP. The controller state is read by the code's own ros_state.py.

Publishes  ibvs/target_point  geometry_msgs/PointStamped  (as udp_target_receiver.py does)
           detection/*       camera, mask, skeleton, heatmap, candidates, ... (detection_topics.py)
Service    ~reset             std_srvs/Trigger            drop the target, search again ('r')
"""
import json
import os
import signal
import sys
from pathlib import Path

import rospy
from geometry_msgs.msg import PointStamped
from std_srvs.srv import Trigger, TriggerResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))   # catkin starts this through a wrapper
import py38_compat   # noqa: E402
from detection_topics import DetectionTopics   # noqa: E402


def to_point(packet, now):
    """The vision's packet {px, py[, size][, age]} as the controller's message: the same meaning
    udp_target_receiver.py gives it."""
    msg = PointStamped()
    age = packet.get("age")
    msg.header.stamp = now - rospy.Duration(age) if age else now   # when the frame was taken
    msg.header.frame_id = "camera"
    msg.point.x, msg.point.y, msg.point.z = packet["px"], packet["py"], packet.get("size", 0.0)
    return msg


def ros_sender(udp_sender_class, publisher):
    """The code's UDPSender, with its socket swapped for the publisher."""

    class Socket:
        def sendto(self, payload, _address):
            publisher.publish(to_point(json.loads(payload), rospy.Time.now()))

        def close(self):
            pass

    def make():
        sender = udp_sender_class()
        sender._sock.close()
        sender._sock = Socket()
        return sender

    return make


def _interrupt(*_):
    raise KeyboardInterrupt


def main():
    # Signals stay Python's, so Ctrl+C / roslaunch end the vision loop through its own cleanup
    rospy.init_node("perching_vision", disable_signals=True)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _interrupt)

    code_root = Path(rospy.get_param("~code_root")).resolve()
    out = Path(rospy.get_param("~recordings_dir")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)   # HailoRT writes hailort.log into the working directory
    publisher = rospy.Publisher("ibvs/target_point", PointStamped, queue_size=1)

    sys.dont_write_bytecode = True
    py38_compat.install(str(code_root))
    sys.path.insert(0, str(code_root / "UDP_client"))
    import pipeline_factory
    import main_record
    import reset_key

    pipeline_factory.SOURCE_TYPE = rospy.get_param("~source", "econ")
    pipeline_factory.DETECTION_MODE = rospy.get_param("~detection_mode", "branch")
    pipeline_factory.MP4_PATH = rospy.get_param("~video", "") or None   # for source mp4 (tests)
    main_record.RECORDINGS_DIR = out
    main_record.UDPSender = ros_sender(main_record.UDPSender, publisher)
    DetectionTopics().attach(main_record)

    def reset(_request):
        reset_key._pressed.set()   # what the 'r' key does
        return TriggerResponse(success=True, message="target dropped, searching")

    rospy.Service("~reset", Trigger, reset)

    finished = []
    # "rosnode kill" only tells rospy: turn it into the same interrupt as Ctrl+C
    rospy.on_shutdown(lambda: None if finished else os.kill(os.getpid(), signal.SIGINT))
    try:
        main_record.main()
    except KeyboardInterrupt:
        pass
    finally:
        finished.append(True)


if __name__ == "__main__":
    main()
