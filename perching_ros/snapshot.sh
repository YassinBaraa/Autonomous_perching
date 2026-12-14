#!/usr/bin/env bash
# Copy the vision code from the Pi checkout into vision_code/, unchanged (byte for byte). Run it
# again after changing the code there. The checkout is only read.
#   ~/perching_ros/snapshot.sh            (CODE=<checkout> for another one)
set -e
PKG=$(dirname "$(readlink -f "$0")")
CODE=${CODE:-$HOME/Autonomous_perching}
cd "$CODE"
rm -rf "$PKG/vision_code"
find UDP_client ibvs detection_pipeline \
    \( -name 'recordings*' -o -name __pycache__ -o -name '.*' -o -name sam3 -o -name detection_test \) -prune -o \
    -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.npz' -o -name 'yolo*_seg.hef' \) -print |
while read -r file; do
    install -D -m 644 "$file" "$PKG/vision_code/$file"
done
{ echo "Autonomous_perching $(git rev-parse --short HEAD)"; git submodule status ibvs detection_pipeline; } \
    > "$PKG/vision_code/VERSION"
echo "$(find "$PKG/vision_code" -type f | wc -l) files copied to $PKG/vision_code"
