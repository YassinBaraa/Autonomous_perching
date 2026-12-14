#!/usr/bin/env bash
# Create (the first time) or start the perching container and open a shell in it. On the Pi:
#   ~/perching_ros/docker/run.sh
# then inside:  /root/uav_ws/src/perching_ros/start.sh
# It is separate from uav_ros_stack_binary. Do not run both stacks at once: same camera, AI HAT,
# flight controller and roscore.
set -e
NAME=${NAME:-perching_ros}
PKG=$(dirname "$(dirname "$(readlink -f "$0")")")
if ! docker container inspect "$NAME" >/dev/null 2>&1; then
    mkdir -p ~/perching_recordings ~/bags ~/rosbag_default
    docker run -d --init --name "$NAME" --network host --privileged -v /dev:/dev \
        -v "$PKG":/root/uav_ws/src/perching_ros \
        -v ~/perching_recordings:/root/perching_recordings \
        -v ~/bags:/root/bags -v ~/rosbag_default:/root/rosbag_default \
        -e UAV_NAMESPACE=red -e TERM=xterm-256color perching_ros:latest sleep infinity
    docker exec "$NAME" bash -c "source /root/uav_ws/devel/setup.bash && cd /root/uav_ws && catkin build perching_ros --no-status"
fi
docker start "$NAME" >/dev/null
if [ -t 0 ]; then
    exec docker exec -it "$NAME" bash
fi
echo "container '$NAME' is running; open a shell with: docker exec -it $NAME bash"
