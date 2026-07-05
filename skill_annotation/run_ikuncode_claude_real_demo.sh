#!/usr/bin/env bash
set -euo pipefail

# IKunCode Claude VLM runner for semantic skill annotation.
# Keep the real API key outside the repo. Set it in your shell before running:
#   export VLM_API_KEY="your-ikuncode-claude-token"
if [[ -z "${VLM_API_KEY:-}" ]]; then
  echo "ERROR: VLM_API_KEY is not set. Run: export VLM_API_KEY='<your IKunCode Claude token>'" >&2
  exit 2
fi

cd /home/dxl/MOE

export VLM_BASE_URL="https://api.ikuncode.cc"
export VLM_MODEL_NAME="claude-sonnet-4-6"
export VLM_MAX_FRAMES="${VLM_MAX_FRAMES:-4}"
export VLM_JPEG_QUALITY="${VLM_JPEG_QUALITY:-70}"
export VLM_SEND_IMAGES="${VLM_SEND_IMAGES:-1}"

VIDEO_PATH="${VIDEO_PATH:-/home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/dxl/MOE/annotations/libero_real_video_ikuncode_claude}"
EPISODE_ID="${EPISODE_ID:-libero_demo_000001}"
TASK_NAME="${TASK_NAME:-pick up the cup and place it on the plate}"

printf 'Testing IKunCode Claude VLM connection...\n'
python skill_annotation/test_vlm_connection.py \
  --vlm_mode ikuncode_claude \
  --video_path "$VIDEO_PATH"

printf '\nRunning first_demo semantic skill annotation...\n'
python skill_annotation/run_skill_annotation.py \
  --mode first_demo \
  --task_name "$TASK_NAME" \
  --object_list cup plate table \
  --video_path "$VIDEO_PATH" \
  --episode_id "$EPISODE_ID" \
  --output_dir "$OUTPUT_DIR" \
  --vlm_mode ikuncode_claude

printf '\nDone. Outputs are under: %s\n' "$OUTPUT_DIR"
