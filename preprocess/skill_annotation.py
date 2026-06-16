"""
Offline VLM-based skill annotation for SMoDP.

Uses a Vision-Language Model (e.g., Qwen3-VL) to decompose demonstrations
into open-vocabulary verb-noun skill segments. These annotations are used
during training to supervise the skill predictor and contrastive alignment.

Usage:
    python skill_annotation.py \
        --benchmark libero_10 \
        --data_path /path/to/libero/datasets \
        --output skill_annotations.json \
        --vlm_model Qwen/Qwen3-VL-7B \
        --downsample_factor 5
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SKILL_EXTRACTION_PROMPT = """You are analyzing a robot manipulation demonstration video.
The task instruction is: "{instruction}"

Watch the video carefully and decompose the robot's behavior into a sequence of
atomic manipulation skills. Each skill should be a verb-noun pair describing
a single primitive action.

Examples of valid skills:
- approach bowl
- pick up bowl
- move towards drawer
- place bowl in drawer
- open drawer
- close gripper
- retract arm

Output a JSON list of skills with their temporal boundaries (as frame indices).
Format:
[
  {{"skill": "approach bowl", "start_frame": 0, "end_frame": 15}},
  {{"skill": "pick up bowl", "start_frame": 16, "end_frame": 30}},
  ...
]

Be specific about objects. Use the objects mentioned in the instruction.
Each skill should describe exactly one atomic action.
Ensure skills cover the entire trajectory without gaps.
"""

TEMPORAL_PARTITION_PROMPT = """Given the following skills identified in a robot manipulation video:
{skills}

The video has {total_frames} frames (downsampled by factor {downsample_factor} from {original_frames} original frames).
The task instruction is: "{instruction}"

Estimate the temporal boundaries (start_frame, end_frame) for each skill in terms
of the ORIGINAL frame indices (before downsampling).

Output a JSON list:
[
  {{"skill": "skill_name", "start_frame": 0, "end_frame": N}},
  ...
]

Ensure boundaries cover the full trajectory [0, {original_frames}] without gaps or overlaps.
"""


def downsample_frames(frames: np.ndarray, factor: int) -> np.ndarray:
    return frames[::factor]


def annotate_with_vlm(
    vlm_model,
    vlm_processor,
    frames: np.ndarray,
    instruction: str,
    downsample_factor: int,
    original_length: int,
) -> List[Dict]:
    """
    Use VLM to extract skill annotations from a video.
    Returns list of {skill, start_frame, end_frame} dicts.
    """
    prompt = SKILL_EXTRACTION_PROMPT.format(instruction=instruction)

    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": frames},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = vlm_processor(messages, return_tensors="pt").to(vlm_model.device)
        outputs = vlm_model.generate(**inputs, max_new_tokens=1024)
        response = vlm_processor.decode(outputs[0], skip_special_tokens=True)

        start_idx = response.find("[")
        end_idx = response.rfind("]") + 1
        if start_idx >= 0 and end_idx > start_idx:
            skills = json.loads(response[start_idx:end_idx])
        else:
            logger.warning("Could not parse VLM output, using fallback")
            skills = [{"skill": instruction, "start_frame": 0, "end_frame": original_length - 1}]

        for s in skills:
            s["start_frame"] = int(s["start_frame"] * downsample_factor)
            s["end_frame"] = min(int(s["end_frame"] * downsample_factor), original_length - 1)

    except Exception as e:
        logger.error("VLM annotation failed: %s", str(e))
        skills = [{"skill": instruction, "start_frame": 0, "end_frame": original_length - 1}]

    return skills


def generate_fallback_annotations(instruction: str, trajectory_length: int) -> List[Dict]:
    """
    Generate simple heuristic-based annotations when VLM is unavailable.
    Splits trajectory into approach/execute/complete phases.
    """
    parts = instruction.lower().split()
    verb = parts[0] if parts else "manipulate"
    obj = " ".join(parts[1:]) if len(parts) > 1 else "object"

    t1 = trajectory_length // 3
    t2 = 2 * trajectory_length // 3

    return [
        {"skill": f"approach {obj}", "start_frame": 0, "end_frame": t1 - 1},
        {"skill": f"{verb} {obj}", "start_frame": t1, "end_frame": t2 - 1},
        {"skill": f"complete {verb}", "start_frame": t2, "end_frame": trajectory_length - 1},
    ]


def annotate_libero_benchmark(
    benchmark_name: str,
    data_path: str,
    output_path: str,
    vlm_model_name: str = None,
    downsample_factor: int = 5,
    use_fallback: bool = False,
):
    """
    Annotate all demonstrations in a LIBERO benchmark with skill labels.
    """
    sys.path.insert(0, str(Path(__file__).absolute().parents[1]))

    from libero.libero import get_libero_path
    from libero.libero.benchmark import get_benchmark

    if data_path is None:
        data_path = get_libero_path("datasets")

    benchmark_instance = get_benchmark(benchmark_name)()
    num_tasks = benchmark_instance.get_num_tasks()

    vlm_model = None
    vlm_processor = None

    if vlm_model_name and not use_fallback:
        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor
            logger.info("Loading VLM: %s", vlm_model_name)
            vlm_processor = AutoProcessor.from_pretrained(vlm_model_name)
            vlm_model = AutoModelForVision2Seq.from_pretrained(
                vlm_model_name, torch_dtype="auto", device_map="auto"
            )
            logger.info("VLM loaded successfully")
        except Exception as e:
            logger.warning("Failed to load VLM (%s), using fallback annotations", str(e))
            use_fallback = True

    annotations = {}

    for task_idx in range(num_tasks):
        task_name = benchmark_instance.get_task_names()[task_idx]
        instruction = benchmark_instance.get_task(task_idx).language
        demo_file = os.path.join(data_path, benchmark_instance.get_task_demonstration(task_idx))

        logger.info("Annotating task %d/%d: %s", task_idx + 1, num_tasks, task_name)

        try:
            import h5py
            with h5py.File(demo_file, "r") as f:
                demo_keys = [k for k in f["data"].keys() if k.startswith("demo_")]
                task_annotations = {}

                for demo_key in demo_keys:
                    demo_data = f["data"][demo_key]
                    traj_len = demo_data["actions"].shape[0]

                    if use_fallback or vlm_model is None:
                        skills = generate_fallback_annotations(instruction, traj_len)
                    else:
                        if "obs" in demo_data and "agentview_rgb" in demo_data["obs"]:
                            frames = np.array(demo_data["obs"]["agentview_rgb"])
                            ds_frames = downsample_frames(frames, downsample_factor)
                            skills = annotate_with_vlm(
                                vlm_model, vlm_processor,
                                ds_frames, instruction,
                                downsample_factor, traj_len,
                            )
                        else:
                            skills = generate_fallback_annotations(instruction, traj_len)

                    task_annotations[demo_key] = {
                        "instruction": instruction,
                        "trajectory_length": traj_len,
                        "skills": skills,
                    }

                annotations[task_name] = task_annotations

        except Exception as e:
            logger.error("Failed to annotate task %s: %s", task_name, str(e))
            annotations[task_name] = {}

    with open(output_path, "w") as f:
        json.dump(annotations, f, indent=2)
    logger.info("Saved annotations to %s", output_path)
    logger.info("Annotated %d tasks, %d total demos",
                len(annotations),
                sum(len(v) for v in annotations.values()))

    return annotations


def main():
    parser = argparse.ArgumentParser(description="SMoDP offline skill annotation")
    parser.add_argument("--benchmark", type=str, default="libero_10",
                        help="LIBERO benchmark name")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to LIBERO datasets")
    parser.add_argument("--output", type=str, default="skill_annotations.json",
                        help="Output JSON file path")
    parser.add_argument("--vlm_model", type=str, default=None,
                        help="VLM model name/path (e.g., Qwen/Qwen3-VL-7B)")
    parser.add_argument("--downsample_factor", type=int, default=5,
                        help="Temporal downsampling factor for VLM input")
    parser.add_argument("--fallback", action="store_true",
                        help="Use heuristic fallback instead of VLM")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    annotate_libero_benchmark(
        benchmark_name=args.benchmark,
        data_path=args.data_path,
        output_path=args.output,
        vlm_model_name=args.vlm_model,
        downsample_factor=args.downsample_factor,
        use_fallback=args.fallback,
    )


if __name__ == "__main__":
    main()
