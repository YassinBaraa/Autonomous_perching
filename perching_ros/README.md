# perching_ros

ROS package that runs the complete perching pipeline, vision and flight control, in one Docker
container on the Raspberry Pi 5 with the AI HAT+ 2 (Hailo-10H). It replaces the arrangement in which
the vision runs on Raspberry Pi OS and sends the target point to the ROS container over UDP.

| | UDP version (`add-size`) | This package (`ros-docker`) |
|---|---|---|
| Vision | Raspberry Pi OS, `UDP_client/main_record.py` | ROS node `perching_vision` in the container |
| Target point | UDP packet, republished by `udp_target_receiver.py` | published directly on `ibvs/target_point` |
| Controller | `ibvs_perching` | `ibvs_perching`, unchanged |
| Container | `uav_ros_stack_binary` | `perching_ros`, built on an image of the former |

The vision code is not modified. `vision_code/` is a byte-identical copy of `UDP_client`, `ibvs` and
`detection_pipeline` from the branch `add-size`; the node only replaces the UDP socket with a ROS
publisher.

**Status (2026-12-14).** Replays of two recorded flights and of the ArUco test video give the same
target points as the UDP version (largest difference 1 px). The camera and the AI HAT+ 2 have been run
live inside the container. Not yet tested: locking on a branch with the live camera, operation with a
connected flight controller, and flight. The UDP version remains the fallback.

## Requirements

- Raspberry Pi 5 with AI HAT+ 2; HailoRT driver and firmware 5.1.1 on the host
  (`hailortcli fw-control identify`). The container's HailoRT version must match.
- Docker, and the ROS stack image `uav_ros_stack_binary:backup-2026-12-14` (ROS noetic, mavros,
  `ibvs_perching` at `bc1789f` in `/root/uav_ws`). **This image is not published**; it exists only on
  the project's Raspberry Pi. Another image of the same stack can be given with
  `--build-arg BASE_IMAGE=<image>`.
- The segmentation models `yolo*_seg.hef`, at least `yolo26s_seg.hef`, in
  `perching_ros/vision_code/detection_pipeline/model/`. They are not in git.

## Installation

From the root of this repository, on the Raspberry Pi:

```bash
mkdir -p perching_ros/vision_code/detection_pipeline/model
cp <models>/yolo*_seg.hef perching_ros/vision_code/detection_pipeline/model/
docker build -t perching_ros:latest perching_ros/docker  # about 20 minutes, needs internet access
perching_ros/docker/run.sh                               # creates the container and opens a shell in it
```

`run.sh` mounts the package folder into the container, so the folder must not be moved afterwards.
Later calls start the existing container.

## Operation

Stop the UDP version first: both use the same camera, AI HAT, flight controller link and `roscore`.
The commands below are run inside the container (`perching_ros/docker/run.sh`).

**Complete pipeline** (roscore, mavros, controller and vision, in a tmux session). With a flight
controller connected this commands the vehicle; remove the propellers for bench tests.

```bash
/root/uav_ws/src/perching_ros/start.sh
```

It calls `start_udp.sh` of `ibvs_perching` unchanged and adds a tmux window `vision`. Flight settings
are in the CONFIG block of that script, inside the container
(`/root/uav_ws/src/ibvs_perching/startup/real_world/start_udp.sh`).

**Vision only** (no controller, no mavros; cannot command the vehicle):

```bash
roslaunch perching_ros perching.launch controller:=false
```

Stop with Ctrl+C (in the `vision` window for the complete pipeline), so that the recordings are
finalized.

### Options

Arguments, given to `roslaunch` or after `start.sh`:

| Argument | Default | Meaning |
|---|---|---|
| `detection_mode` | `branch` | `branch` or `aruco` |
| `source` | `econ` | camera: `econ`, `dsj`, or `mp4` together with `video:=<file>` |
| `image_rate` | `5` | highest rate of the `detection/*` images [Hz] |
| `recordings_dir` | `/root/perching_recordings` | output folder in the container |

Environment variables, set before the command (`LIVE_VIEW=0 .../start.sh`). With `start.sh` they apply
only if no tmux server is running yet (`tmux kill-server`):

| Variable | Default | Meaning |
|---|---|---|
| `LIVE_VIEW` | `1` | browser view on port 8080 |
| `LIVE_VIEW_MANUAL` | `0` | `1`: no target is locked until the operator chooses a branch |
| `DETECTOR_MODEL` | `yolo26s` | `yolo11s`, `yolo11m`, `yolo26s`, `yolo26m` or `yolo26l` |

## ROS interface

Names are relative to the vehicle's namespace (`UAV_NAMESPACE`, default `red`).

| Topic | Type | Content |
|---|---|---|
| `ibvs/target_point` | `geometry_msgs/PointStamped` | x, y: target [px]; z: branch width [px]; stamp: time the frame was taken |
| `detection/cam/compressed` | `sensor_msgs/CompressedImage` | camera image after correction and rotation |
| `detection/overlay/compressed` | `sensor_msgs/CompressedImage` | mask, skeleton and candidates drawn on the image |
| `detection/mask/compressed` | `sensor_msgs/CompressedImage` | branch mask |
| `detection/skeleton/compressed` | `sensor_msgs/CompressedImage` | branch centre lines |
| `detection/heatmap/compressed` | `sensor_msgs/CompressedImage` | distance to the branch edge, colour-coded |
| `detection/candidates` | `std_msgs/String` (JSON) | detections, scored candidates, rejected candidates with the reason |
| `detection/best_candidate` | `geometry_msgs/PointStamped` | x, y [px]; z: score |
| `detection/status` | `std_msgs/String` (JSON) | per frame: point, lock state, rate, branch width, events |

- The node follows `ibvs/state` and holds the target point while the controller climbs.
- The service `perching_vision/reset` (`std_srvs/Trigger`) drops the target and restarts the search.
- While a branch is tracked the detector is paused, so only `cam`, `status` and `ibvs/target_point` are
  updated. In ArUco mode only these three are published.
- Images are encoded only for topics that have a subscriber. With all topics subscribed, the search loop
  slowed from about 50 to 55 ms per frame. `rosbag record -a` subscribes to all of them; to exclude the
  images: `rosbag record -a -x "/red/detection/.*compressed"`.

## Live view and recordings

- Live view: `http://<address of the Pi>:8080`, with branch selection, reset, exposure and confidence.
  The keys `r` and `1`-`9` of the UDP version work on this page, not in the terminal.
- Every run is recorded to `~/perching_recordings` on the Pi (raw video, detection overlay, per-frame
  data). Recording cannot be switched off.
- Overlay video after a run, on the Pi:
  `python3 perching_ros/vision_code/UDP_client/overlay.py ~/perching_recordings/<date_time>`

## Updating the vision code

The vision code is developed on the branch `add-size`. After a change there, run `snapshot.sh` with the
path of that checkout (default `~/Autonomous_perching`) and restart the vision:

```bash
CODE=<checkout of add-size> perching_ros/snapshot.sh
```

`vision_code/VERSION` states the commits of the copy. The controller is the one in the container's
`/root/uav_ws`; the folder `ibvs_perching/` of this branch is a copy of the same version.

## Files

| Path | Purpose |
|---|---|
| `scripts/vision_node.py` | the node: runs the vision's main loop and publishes its target point |
| `scripts/detection_topics.py` | the `detection/*` topics |
| `scripts/py38_compat.py` | lets the container's Python 3.8 load the unmodified code |
| `launch/perching.launch` | vision, optionally with the controller |
| `start.sh` | complete pipeline in tmux |
| `vision_code/` | the vision code, unmodified |
| `snapshot.sh` | refreshes `vision_code/` from a checkout of `add-size` |
| `docker/` | image definition and container start script |
| `tests/` | replay of recordings and comparison with the UDP version |

## Known limitations

- The Pi became unresponsive twice while VS Code was attached to the container. The same pipeline ran
  without problems otherwise. The cause is not proven; use a plain terminal or SSH.
- The e-con camera uses a fixed exposure of 8 ms, which overexposes bright scenes. Adjust it in the live
  view before outdoor use.
