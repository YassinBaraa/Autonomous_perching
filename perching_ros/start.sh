#!/usr/bin/env bash
# The usual start_udp.sh, unchanged (roscore, mavros, controller), plus the vision in one more tmux
# window instead of on the Pi. Inside the perching container:
#   /root/uav_ws/src/perching_ros/start.sh [perching.launch arguments, e.g. detection_mode:=aruco]
# Flight settings are in the CONFIG block of start_udp.sh, as before.
session=ibvs_perching_udp
vision="until rostopic list >/dev/null 2>&1; do sleep 1; done
        roslaunch perching_ros perching.launch controller:=false $* 2>&1 |
        tee -i /root/perching_recordings/run_\$(date +%Y%m%d_%H%M%S).log
        exec bash"
(
    for _ in $(seq 60); do tmux has-session -t $session 2>/dev/null && break; sleep 1; done
    tmux new-window -d -t $session -n vision bash -ic "$vision"
) &
cd "$(rospack find ibvs_perching)/startup/real_world" && exec ./start_udp.sh
