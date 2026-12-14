# Perching vision environment: the drone's ROS noetic image plus what the AI HAT+ 2 (Hailo-10H) and
# the camera need. The HailoRT version must match the Pi host's driver and firmware
# (check on the host: hailortcli fw-control identify).
#
#   docker build -t perching_ros:latest ~/perching_ros/docker      (about 20 minutes, needs internet)
#
ARG BASE_IMAGE=uav_ros_stack_binary:backup-2026-12-14
FROM ${BASE_IMAGE}

ARG HAILORT_VERSION=5.1.1
ARG HAILORT_COMMIT=1adb3306b57f0bc44166a5ecb1b87c4c116ae0e7
ARG JOBS=3

# v4l2-ctl: camera exposure (EconSource and the live view)
RUN apt-get update \
 && apt-get install -y --no-install-recommends v4l-utils \
 && rm -rf /var/lib/apt/lists/*

# HailoRT, built from source: the Pi host's libraries need a newer glibc than Ubuntu 20.04 has
RUN git clone --depth 1 --branch v${HAILORT_VERSION} https://github.com/hailo-ai/hailort /tmp/hailort \
 && cd /tmp/hailort \
 && test "$(git rev-parse HEAD)" = "${HAILORT_COMMIT}" \
 && cmake -S. -Bbuild -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build --config Release --parallel ${JOBS} \
 && cmake --install build \
 && ldconfig \
 && cd hailort/libhailort/bindings/python/platform \
 && pip3 install --no-deps --no-build-isolation . \
 && rm -rf /tmp/hailort

# Python packages of the vision, pinned to the versions that were tested
RUN pip3 install --no-deps \
      PyWavelets==1.4.1 imageio==2.35.1 lazy_loader==0.4 networkx==3.1 packaging==26.2 \
      pillow==10.4.0 scikit-image==0.21.0 supervision==0.25.1 tifffile==2023.7.10 tqdm==4.70.1

# The Pi's OpenCV version (the flight-tested one). Ubuntu's 4.2 has no cv2.aruco.ArucoDetector,
# which the ArUco landing mode needs. Without windows ("headless"): nothing here draws to a screen.
RUN pip3 install --no-deps opencv-python-headless==4.10.0.84

# The ROS image sets matplotlib to Qt5, which it does not have: "import supervision" failed on it
ENV MPLBACKEND=Agg

RUN python3 -c "import hailo_platform, cv2, numpy, scipy, skimage, supervision, yaml, defusedxml" \
 && hailortcli --version \
 && command -v v4l2-ctl
