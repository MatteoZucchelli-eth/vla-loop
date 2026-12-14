#!/usr/bin/env bash
# Download NVIDIA's LIBERO checkpoints and the LIBERO LeRobot datasets into /data.
# Run in the policy container (it has the `hf` CLI):  bash scripts/download.sh
set -euo pipefail

SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"

for s in $SUITES; do
  hf download nvidia/GR00T-N1.7-LIBERO \
    --include "$s/config.json" "$s/embodiment_id.json" "$s/model-*.safetensors" \
              "$s/model.safetensors.index.json" "$s/processor_config.json" "$s/statistics.json" \
    --local-dir /data/checkpoints/GR00T-N1.7-LIBERO

  ds="${s}_no_noops_1.0.0_lerobot"
  hf download --repo-type dataset "IPEC-COMMUNITY/$ds" --local-dir "/data/datasets/$ds"
  cp /workspace/third_party/Isaac-GR00T/examples/LIBERO/modality.json "/data/datasets/$ds/meta/"
done

# libero_goal has one corrupted wrist video; NVIDIA ships a fixed copy.
if [[ " $SUITES " == *" libero_goal "* ]]; then
  cp /workspace/third_party/Isaac-GR00T/examples/LIBERO/patches/episode_000082.mp4 \
     /data/datasets/libero_goal_no_noops_1.0.0_lerobot/videos/chunk-000/observation.images.wrist_image/
fi
