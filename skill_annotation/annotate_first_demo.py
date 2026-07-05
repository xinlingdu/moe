
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Iterable, Dict
import numpy as np
try:
    from .prompts import build_first_demo_prompt; from .video_utils import get_video_metadata, mock_video_metadata; from .vlm_client import get_vlm_client; from .postprocess import normalize_skill_segments, build_skill_template; from .export_frame_labels import segments_to_frame_labels
except ImportError:
    from prompts import build_first_demo_prompt; from video_utils import get_video_metadata, mock_video_metadata; from vlm_client import get_vlm_client; from postprocess import normalize_skill_segments, build_skill_template; from export_frame_labels import segments_to_frame_labels

def annotate_first_demo(task_name: str, object_list: Iterable[str], video_path: str | None, episode_id: str, output_dir: str | Path, vlm_mode: str="mock", dry_run: bool=False) -> Dict[str,Path]:
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); meta=mock_video_metadata() if dry_run else get_video_metadata(video_path)
    prompt=build_first_demo_prompt(task_name,object_list,float(meta["duration"])); raw=get_vlm_client(vlm_mode).segment_first_demo(prompt,video_path,task_name,float(meta["duration"]))
    normalized,warns=normalize_skill_segments(raw,task_name,float(meta["duration"])); template=build_skill_template(task_name,normalized)
    segments={"episode_id":episode_id,"task_name":task_name,"video_path":str(video_path) if video_path else "<dry_run_mock_video>","fps":float(meta["fps"]),"duration":float(meta["duration"]),"total_frames":int(meta["total_frames"]),"skill_details":normalized["skill_details"]}
    labels,ids=segments_to_frame_labels(segments)
    paths={"template_path":out/"skill_template.json","segments_path":out/f"{episode_id}_skill_segments.json","labels_path":out/f"{episode_id}_frame_labels.json","ids_path":out/f"{episode_id}_skill_ids.npy","prompt_path":out/f"{episode_id}_first_demo_prompt.txt","raw_path":out/f"{episode_id}_raw_vlm_response.json"}
    for p,obj in [(paths["template_path"],template),(paths["segments_path"],segments),(paths["labels_path"],labels),(paths["raw_path"],raw)]:
        with open(p,"w",encoding="utf-8") as f: json.dump(obj,f,indent=2,ensure_ascii=False)
    paths["prompt_path"].write_text(prompt,encoding="utf-8"); np.save(paths["ids_path"],ids)
    if warns: (out/f"{episode_id}_postprocess_warnings.txt").write_text("\n".join(warns),encoding="utf-8")
    return paths

def main():
    p=argparse.ArgumentParser(); p.add_argument("--task_name",required=True); p.add_argument("--object_list",nargs="+",required=True); p.add_argument("--video_path",required=True); p.add_argument("--episode_id",required=True); p.add_argument("--output_dir",required=True); p.add_argument("--vlm_mode",default="mock",choices=["mock","openai_compatible","gemini_compatible","ikuncode_gemini","anthropic_compatible","ikuncode_claude"]); a=p.parse_args()
    for k,v in annotate_first_demo(a.task_name,a.object_list,a.video_path,a.episode_id,a.output_dir,a.vlm_mode).items(): print(f"{k}: {v}")
if __name__=="__main__": main()
