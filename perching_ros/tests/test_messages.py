#!/usr/bin/env python3
"""The message the vision node publishes must equal the one the old chain produced:
UDPSender -> network -> ibvs_perching's udp_target_receiver.py. Runs in the container, no roscore.

    python3 test_messages.py <code root>
"""
import json
import math
import random
import sys
import types
from pathlib import Path

import rospkg
import rospy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import vision_node

sys.path.insert(0, str(Path(sys.argv[1]) / "UDP_client"))
from client.udp_client import UDPSender

sys.path.insert(0, str(Path(rospkg.RosPack().get_path("ibvs_perching")) / "scripts"))
from udp_target_receiver import UdpTargetReceiver

NOW = rospy.Time(1000, 500000000)
sent, published = [], []


class Capture:
    def publish(self, msg):
        published.append(msg)


class Socket:
    def sendto(self, payload, address):
        sent.append(payload)

    def close(self):
        pass


# reference: the sender's own packet, parsed and published by the receiver's own methods
reference_sender = UDPSender()
reference_sender._sock.close()
reference_sender._sock = Socket()
receiver = types.SimpleNamespace(frame_id="camera", point_pub=Capture())


def reference(payload, arrival):
    px, py, age, size = UdpTargetReceiver.parse(receiver, payload)
    UdpTargetReceiver.publish(receiver, px, py, arrival - rospy.Duration(age) if age else arrival, size)
    return published.pop()


rospy.Time.now = staticmethod(lambda: NOW)
new_sender = vision_node.ros_sender(UDPSender, Capture())()

# t_frame is compared with the sender's own clock: fixed, so both see the same age
import client.udp_client as udp_module
udp_module.time = types.SimpleNamespace(monotonic=lambda: 50.0)

random.seed(1)
cases = [(10.4, 20.6, None, None), (0, 0, 0.0, 50.0), (719.5, 1279.5, -3.0, 49.0),
         (5, 6, math.nan, 48.9), (5, 6, math.inf, 50.1), (5, 6, 0.004, 40.0), (360, 640, 37.256, 49.95)]
cases += [(random.uniform(-5, 725), random.uniform(-5, 1285), random.choice([None, random.uniform(0, 90)]),
           random.choice([None, 50.0 - random.uniform(-0.1, 1.2)])) for _ in range(5000)]
import contextlib
import io
for px, py, size, t_frame in cases:
    with contextlib.redirect_stdout(io.StringIO()):
        reference_sender.send(px, py, size=size, t_frame=t_frame)
        new_sender.send(px, py, size=size, t_frame=t_frame)
    expected, got = reference(sent.pop(), NOW), published.pop()
    assert got == expected, (px, py, size, t_frame, json.dumps(str(expected)), str(got))
print(f"{len(cases)} packets: the published messages are identical to the UDP chain's")
