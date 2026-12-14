# Autonomous perching: ROS and Docker version

An autonomous UAV perches on a branch above it, guided by an upward-facing camera. On this branch the
complete pipeline, vision and flight control, runs on ROS in one Docker container on a Raspberry Pi 5
with the AI HAT+ 2.

```
camera -> branch detection (AI HAT+ 2) -> tracking -> ibvs/target_point -> IBVS controller -> mavros -> ArduPilot
```

The branch contains two ROS packages:

| Package | Purpose |
|---|---|
| [perching_ros](perching_ros/README.md) | vision (formerly on Raspberry Pi OS), Docker setup and start scripts. **Start here**: installation, operation, topics |
| [ibvs_perching](ibvs_perching/README.md) | flight controller and mavros setup, by Jakob Domislović: unmodified copy of [ibvs_perching](https://github.com/JakobDomislovic/ibvs_perching) at commit `bc1789f` |

The Docker base image already contains the same version of `ibvs_perching` in `/root/uav_ws/src`, and
the container runs that one. A change to the copy on this branch takes effect only after it is also made
in the container.

The earlier version, with the vision on Raspberry Pi OS and a UDP link to the container, is on the
branch `add-size`, together with the model training, documentation and paper.
