#!/usr/bin/env bash
# Source this file after filling in your provider settings:
#   source /home/dxl/MOE/skill_annotation/vlm_env_example.sh
# Do NOT commit real API keys.

# Required for --vlm_mode openai_compatible
export VLM_API_KEY="replace-with-your-api-key"

# Use the provider's OpenAI-compatible base URL, usually ending in /v1.
# The client will call ${VLM_BASE_URL}/chat/completions.
# You may also set this to the full .../chat/completions endpoint.
export VLM_BASE_URL="https://your-provider.example/v1"

# Must be a vision-capable model that supports image_url inputs.
# Examples depend on your provider: gpt-4o, gpt-4o-mini, qwen-vl-max, qwen2.5-vl-72b-instruct, etc.
export VLM_MODEL_NAME="replace-with-your-vision-model"

# Optional controls for frame sampling and provider compatibility.
export VLM_MAX_FRAMES=8
export VLM_JPEG_QUALITY=75
export VLM_IMAGE_DETAIL="low"

# Some OpenAI-compatible providers reject response_format={"type":"json_object"}.
# If you get HTTP 400 with an otherwise correct model/base URL, try:
# export VLM_USE_RESPONSE_FORMAT=0
export VLM_USE_RESPONSE_FORMAT=1

# If your provider/model does not accept base64 image_url payloads, this disables image sending.
# For real semantic segmentation this should normally remain 1.
export VLM_SEND_IMAGES=1
