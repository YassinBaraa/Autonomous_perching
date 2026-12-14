#!/usr/bin/env python3
"""Write every ibvs/target_point and ibvs/state message to a jsonl file until stopped (tests).

    python3 record_topics.py <out.jsonl>
"""
import json
import sys

import rospy
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String

rospy.init_node("test_recorder")
out = open(sys.argv[1], "w")


def write(**row):
    out.write(json.dumps(row) + "\n")
    out.flush()


def point(msg):
    write(topic="point", x=msg.point.x, y=msg.point.y, size=msg.point.z, frame=msg.header.frame_id,
          age=(rospy.Time.now() - msg.header.stamp).to_sec())


def error(msg):
    write(topic="error", x=msg.point.x, y=msg.point.y)


rospy.Subscriber("/red/ibvs/target_point", PointStamped, point, queue_size=1000)
rospy.Subscriber("/red/ibvs/error", PointStamped, error, queue_size=1000)
rospy.Subscriber("/red/ibvs/state", String, lambda m: write(topic="state", state=m.data), queue_size=100)
rospy.spin()
