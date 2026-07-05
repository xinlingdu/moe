# Offline semantic skill annotation pipeline

This directory contains an independent offline pipeline for semantic skill annotation in the MoE / MoDE / SMoDP codebase. It does not modify the original training code.

Pipeline:

video input -> VLM skill segmentation -> skill segments with temporal boundaries -> frame-level skill labels

## Relation to SMoDP semantic skill annotation

The pipeline is intended for the semantic skill annotation component of “Semantically Structured Mixture-of-Experts for Compositional Robotic Manipulation”. SMoDP-style training needs skill-level semantic supervision so the skill predictor and skill-conditioned expert routing can be aligned with meaningful manipulation primitives instead of only full task-level language.

## Skill definition

Skills are open-vocabulary semantic descriptions, not a fixed closed-set classifier. Use concise verb-noun phrases such as:

- approach cup
- grasp cup
- lift cup
- move cup to plate
- place cup on plate
- release cup

The first demonstration of a task discovers the skill descriptions and temporal boundaries. Later demonstrations for the same task reuse the first demonstration's `skill_template.json` and only predict temporal boundaries. This avoids synonym drift such as `grasp cup`, `grab cup`, `pick up cup`, and `hold cup` being treated as separate skill categories.

## Files

- `prompts.py`: first-demo discovery prompt and template-based segmentation prompt.
- `video_utils.py`: OpenCV-based fps/frame/duration metadata, frame sampling, frame/time conversion.
- `vlm_client.py`: VLM abstraction with `mock` mode and reserved `openai_compatible` mode.
- `postprocess.py`: JSON validation, temporal boundary correction, full-video coverage checks, template consistency checks, zero-based `skill_id` assignment.
- `annotate_first_demo.py`: annotates the first demo and writes a task skill template.
- `annotate_episode_with_template.py`: annotates later demos using an existing template.
- `export_frame_labels.py`: converts skill temporal boundaries to frame-level labels and compact `.npy` arrays.
- `run_skill_annotation.py`: unified command-line entry point.
- `examples/`: mock config and mock VLM responses.

## Output layout

For each task, save outputs under:

`/home/dxl/MOE/annotations/<task_name>/`

Example:

```text
annotations/pick_cup_place_plate/
  skill_template.json
  demo_000001_skill_segments.json
  demo_000001_frame_labels.json
  demo_000001_skill_ids.npy
  demo_000002_skill_segments.json
  demo_000002_frame_labels.json
  demo_000002_skill_ids.npy
```

`skill_template.json` maps zero-based skill ids to open-vocabulary descriptions. `*_skill_segments.json` stores temporal boundaries. `*_frame_labels.json` stores one label per frame. `*_skill_ids.npy` stores an integer array of shape `[total_frames]`.

## Dry run with mock VLM

Dry run does not require a real video or OpenCV. It assumes:

- fps: 30.0
- total_frames: 240
- duration: 8.0 seconds

```bash
cd /home/dxl/MOE
python skill_annotation/run_skill_annotation.py \
  --mode dry_run \
  --output_dir /home/dxl/MOE/annotations/debug_mock \
  --vlm_mode mock
```

## First demo: generate skill template

```bash
cd /home/dxl/MOE
python skill_annotation/run_skill_annotation.py \
  --mode first_demo \
  --task_name "pick up the cup and place it on the plate" \
  --object_list cup plate table \
  --video_path /path/to/demo_000001.mp4 \
  --episode_id demo_000001 \
  --output_dir /home/dxl/MOE/annotations/pick_cup_place_plate \
  --vlm_mode mock
```

Outputs:

- `skill_template.json`
- `demo_000001_skill_segments.json`
- `demo_000001_frame_labels.json`
- `demo_000001_skill_ids.npy`

## Later demos: reuse template

```bash
cd /home/dxl/MOE
python skill_annotation/run_skill_annotation.py \
  --mode with_template \
  --task_name "pick up the cup and place it on the plate" \
  --object_list cup plate table \
  --video_path /path/to/demo_000002.mp4 \
  --episode_id demo_000002 \
  --template_path /home/dxl/MOE/annotations/pick_cup_place_plate/skill_template.json \
  --output_dir /home/dxl/MOE/annotations/pick_cup_place_plate \
  --vlm_mode mock
```

In template mode, the VLM is not allowed to rename skills. `postprocess.py` enforces the template descriptions and order.

## Export frame labels only

```bash
cd /home/dxl/MOE
python skill_annotation/run_skill_annotation.py \
  --mode export_frame_labels \
  --segments_path /home/dxl/MOE/annotations/pick_cup_place_plate/demo_000002_skill_segments.json \
  --output_dir /home/dxl/MOE/annotations/pick_cup_place_plate
```

## OpenAI-compatible VLM mode

The client supports an OpenAI-compatible multimodal chat interface. It samples frames from the input video, encodes them as JPEG base64 `image_url` payloads, and asks the model to return JSON.

Configure it with environment variables:

```bash
export VLM_API_KEY=...
export VLM_BASE_URL=https://your-provider.example/v1
export VLM_MODEL_NAME=your-vision-capable-model

# Optional provider-compatibility controls
export VLM_MAX_FRAMES=8
export VLM_JPEG_QUALITY=75
export VLM_IMAGE_DETAIL=low
export VLM_USE_RESPONSE_FORMAT=1
export VLM_SEND_IMAGES=1
```

You can copy and edit:

```bash
cp /home/dxl/MOE/skill_annotation/vlm_env_example.sh /tmp/vlm_env.sh
# edit /tmp/vlm_env.sh, then:
source /tmp/vlm_env.sh
```

Do not commit real API keys. If your provider rejects `response_format={"type":"json_object"}`, set:

```bash
export VLM_USE_RESPONSE_FORMAT=0
```

If your provider's variable is the full chat completions endpoint rather than a `/v1` base URL, `VLM_BASE_URL` may also be set directly to `.../chat/completions`.

Before running full annotation, smoke-test the endpoint:

```bash
cd /home/dxl/MOE
python skill_annotation/test_vlm_connection.py \
  --video_path /home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4
```

For IKunCode, the recommended mode for this video-frame semantic segmentation task is Gemini-compatible, because IKunCode docs list Gemini models as supporting image recognition and 1M context:

```bash
export VLM_API_KEY="your-ikuncode-gemini-token"
export VLM_BASE_URL="https://api.ikuncode.cc"
export VLM_MODEL_NAME="gemini-3-flash-preview"

python skill_annotation/test_vlm_connection.py \
  --vlm_mode ikuncode_gemini \
  --video_path /home/dxl/MOE/data/lerobot_libero_sample/libero_sample_12s.mp4
```

Then use `--vlm_mode ikuncode_gemini` for annotation. For GPT/Codex-style OpenAI-compatible providers, use `--vlm_mode openai_compatible`. If the required variables are missing, the program raises a clear error and recommends `--vlm_mode mock`.

## Post-processing behavior

`postprocess.py` checks:

1. VLM output is valid JSON.
2. `task_skill_count` and `skill_details` exist.
3. Each skill has `skill_number`, `temporal_boundary`, and `description`.
4. Boundaries are `[start, end]` numeric pairs.
5. First start is corrected to `0.0`.
6. Last end is corrected to video duration.
7. Each segment start is corrected to previous segment end.
8. Boundaries are monotonic and non-overlapping.
9. Abnormally short skills warn; in non-template mode they can be merged when safe.
10. Template mode preserves skill descriptions exactly.
11. Zero-based `skill_id` is generated.
12. Unsafe cases raise explicit errors instead of silently producing labels.

## How to connect to training later

Recommended next integration points:

1. Extend `mode/datasets/libero_data_module.py`, especially `TranslatedSequenceVLDataset.__getitem__`, to map each sequence/action-window index to `skill_id` and `skill_label` from the annotation files.
2. Add `skill_annotation_dir` and `use_skill_labels` to `conf/datamodule/libero.yaml`.
3. Pass `skill_label` in the batch so `mode/models/smodp_agent.py` uses real skill labels instead of falling back to `lang_text`.
4. Optionally pass `skill_id` for auxiliary supervision, routing diagnostics, or per-skill evaluation.
5. Align `conf/model/smodp_agent.yaml:model.skill_annotations_path` with an aggregate annotation index if the training code continues to load a single JSON file.
