
from __future__ import annotations
from typing import Iterable, Mapping

def _format_object_list(object_list: Iterable[str] | str) -> str:
    return object_list if isinstance(object_list, str) else ", ".join(str(x) for x in object_list)

def build_first_demo_prompt(task_name: str, object_list: Iterable[str] | str, duration: float) -> str:
    objects = _format_object_list(object_list)
    return f"""Task: {task_name}

Objects in the scene: {objects}

Video duration: {duration:.3f} seconds

Analyze the provided robot demonstration video step by step.

Your goal is to segment the full video into primitive manipulation skills.

Rules:

1. Each skill must describe only one atomic robot action.
2. Use concise verb-noun structure, such as "approach cup", "grasp cup", "place cup on plate".
3. Do not use "and" to connect multiple actions in one skill.
4. Use object names only from the provided object list when possible.
5. Temporal boundaries must cover the entire video duration.
6. Temporal boundaries must be continuous and non-overlapping.
7. Use 0.5-second intervals as the minimum temporal unit.
8. The end time of one skill should equal the start time of the next skill.
9. Prefer 3 to 8 skills for one task unless the task is extremely simple or complex.

Return only valid JSON in this format:

{{
"task_name": "<task name>",
"task_skill_count": <int>,
"skill_details": [
{{
"skill_number": 1,
"temporal_boundary": [<start_time>, <end_time>],
"description": "<verb noun skill>"
}}
]
}}"""

def build_template_segmentation_prompt(task_name: str, object_list: Iterable[str] | str, duration: float, skill_template: Mapping[str, str] | list[str]) -> str:
    objects = _format_object_list(object_list)
    ordered = [skill_template[str(k)] for k in sorted((int(x) for x in skill_template.keys()))] if isinstance(skill_template, Mapping) else list(skill_template)
    skill_description_list = "\n".join(f"{i+1}. {desc}" for i, desc in enumerate(ordered))
    skill_count = len(ordered)
    return f"""Task: {task_name}

Objects in the scene: {objects}

Video duration: {duration:.3f} seconds

This task has been segmented into {skill_count} skills:

{skill_description_list}

Analyze the provided robot demonstration video.

Your goal is to assign temporal boundaries to the given skills.

Rules:

1. Do not change the skill descriptions.
2. Keep the same skill order.
3. Each skill must be temporally contiguous.
4. Temporal boundaries must be continuous and non-overlapping.
5. Boundaries must cover the full video duration.
6. Use 0.5-second intervals as the minimum temporal unit.

Return only valid JSON in this format:

{{
"task_name": "<task name>",
"task_skill_count": <int>,
"skill_details": [
{{
"skill_number": 1,
"temporal_boundary": [<start_time>, <end_time>],
"description": "<original skill description>"
}}
]
}}"""
