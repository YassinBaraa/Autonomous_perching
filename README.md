# Autonomous perching: ROS and Docker version

An autonomous UAV perches on a branch above it, guided by an upward-facing camera. On this branch the
complete pipeline, vision and flight control, runs on ROS in one Docker container on a Raspberry Pi 5
with the AI HAT+ 2.

```
camera -> branch detection (AI HAT+ 2) -> tracking -> ibvs/target_point -> IBVS controller -> mavros -> ArduPilot
```

- **[perching_ros](perching_ros/README.md)**: the ROS package, with installation, operation and topics.
- **Controller**: [ibvs_perching](https://github.com/JakobDomislovic/ibvs_perching), used unchanged at
  commit `bc1789f`; it is part of the Docker base image.

The earlier version, with the vision on Raspberry Pi OS and a UDP link to the container, is on the
branch `add-size`, together with the model training, documentation and paper.
