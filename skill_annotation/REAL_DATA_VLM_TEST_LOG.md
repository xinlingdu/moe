# Real data and VLM API test log

Date: 2026-07-03

## Goal

Use a real robotics video sample to test the offline skill annotation pipeline and attempt to run the OpenAI-compatible VLM API path with the user-provided IkunCode API key.

## Dataset used

Downloaded a small sample from the public Hugging Face LeRobot LIBERO dataset:

- Dataset repo: `lerobot/libero`
- Robot type: Panda
- Video modality: `observation.images.image`
- Source video file: `videos/observation.images.image/chunk-000/file-036.mp4`

Local files:

```text
/home/dxl/MOE/data/lerobot_libero_sample/tasks.parquet
/home/dxl/MOE/data/lerobot_libero_sample/episodes.parquet
/home/dxl/MOE/data/lerobot_libero_sample/demo_000001_image.mp4
/home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4
```

The original LeRobot file is a longer concatenated video. I clipped the first 12 seconds and transcoded it to H.264 for more reliable OpenCV/VLM handling:

```bash
ffmpeg -y -ss 0 -t 12 \
  -i /home/dxl/MOE/data/lerobot_libero_sample/demo_000001_image.mp4 \
  -c:v libx264 -pix_fmt yuv420p \
  /home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4
```

Video metadata verified by the pipeline:

```text
fps: 10.0
total_frames: 120
duration: 12.0 seconds
```

## Code changes made

Updated:

```text
/home/dxl/MOE/skill_annotation/vlm_client.py
```

Change:

- `openai_compatible` mode now samples frames from a real video.
- Sampled frames are JPEG-compressed and attached as `image_url` data URLs in OpenAI-compatible multimodal chat format.
- Controlled by optional env vars:
  - `VLM_MAX_FRAMES`, default `8`
  - `VLM_JPEG_QUALITY`, default `75`

Frame sampling verification:

```text
sample_video_as_data_urls('/home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4')
returned 8 image data URLs.
```

## Real video + mock VLM test

Command:

```bash
cd /home/dxl/MOE
python skill_annotation/run_skill_annotation.py \
  --mode first_demo \
  --task_name "pick up the cup and place it on the plate" \
  --object_list cup plate table \
  --video_path /home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4 \
  --episode_id libero_demo_000001 \
  --output_dir /home/dxl/MOE/annotations/libero_real_video_mock_vlm \
  --vlm_mode mock
```

Result:

```text
success
fps: 10.0
total_frames: 120
duration: 12.0
skill_ids.npy shape: (120,)
first boundary: [0.0, 1.5]
last boundary: [7.0, 12.0]
```

Outputs:

```text
/home/dxl/MOE/annotations/libero_real_video_mock_vlm/skill_template.json
/home/dxl/MOE/annotations/libero_real_video_mock_vlm/libero_demo_000001_skill_segments.json
/home/dxl/MOE/annotations/libero_real_video_mock_vlm/libero_demo_000001_frame_labels.json
/home/dxl/MOE/annotations/libero_real_video_mock_vlm/libero_demo_000001_skill_ids.npy
```

This validates real video metadata reading and frame-level label export, but still uses mock VLM semantics.

## Real video + IkunCode real VLM API attempt

Attempted with:

```text
VLM_BASE_URL=https://api.ikuncode.com/v1
VLM_MODEL_NAME=gpt-4o-mini
VLM_MAX_FRAMES=6
```

Command path:

```bash
python skill_annotation/run_skill_annotation.py \
  --mode first_demo \
  --task_name "pick up the cup and place it on the plate" \
  --object_list cup plate table \
  --video_path /home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4 \
  --episode_id libero_demo_000001 \
  --output_dir /home/dxl/MOE/annotations/libero_real_video_real_vlm_attempt \
  --vlm_mode openai_compatible
```

Result:

```text
failed with HTTP 400 Bad Request from https://api.ikuncode.com/v1/chat/completions
response body was empty
```

I also probed common IkunCode host/path combinations for `/models` and chat completions. The environment returned HTTP 400 or 410 with empty response bodies, so I could not confirm the correct IkunCode base URL/model name from this machine.

## Current status

Completed:

- Real robotics video downloaded.
- Real video clipped/transcoded.
- Pipeline verified on real video with mock VLM.
- OpenAI-compatible VLM client upgraded to send sampled video frames as image data URLs.
- Real IkunCode API attempt made.

Blocked:

- Real VLM call did not succeed because the guessed IkunCode OpenAI-compatible endpoint/model returned HTTP 400.
- Need the exact IkunCode `VLM_BASE_URL` and a vision-capable `VLM_MODEL_NAME` supported by that service.

## Next command once exact IkunCode config is known

```bash
cd /home/dxl/MOE
export VLM_API_KEY='<your key>'
export VLM_BASE_URL='<exact IkunCode OpenAI-compatible base URL>'
export VLM_MODEL_NAME='<vision-capable model name>'
export VLM_MAX_FRAMES=6

python skill_annotation/run_skill_annotation.py \
  --mode first_demo \
  --task_name "pick up the cup and place it on the plate" \
  --object_list cup plate table \
  --video_path /home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4 \
  --episode_id libero_demo_000001 \
  --output_dir /home/dxl/MOE/annotations/libero_real_video_real_vlm \
  --vlm_mode openai_compatible
```
