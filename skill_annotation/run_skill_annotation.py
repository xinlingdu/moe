
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
THIS_DIR=Path(__file__).resolve().parent; REPO_ROOT=THIS_DIR.parent
sys.path.insert(0,str(THIS_DIR)); sys.path.insert(0,str(REPO_ROOT))
from annotate_first_demo import annotate_first_demo
from annotate_episode_with_template import annotate_episode_with_template
from export_frame_labels import export_frame_labels

def run_dry_run(output_dir: str | Path, vlm_mode: str="mock") -> None:
    task="pick up the cup and place it on the plate"; objs=["cup","plate","table"]; out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    first=annotate_first_demo(task,objs,None,"demo_000001",out,vlm_mode,dry_run=True)
    second=annotate_episode_with_template(task,objs,None,"demo_000002",first["template_path"],out,vlm_mode,dry_run=True)
    manifest={"mode":"dry_run","task_name":task,"first_demo_outputs":{k:str(v) for k,v in first.items()},"with_template_outputs":{k:str(v) for k,v in second.items()}}
    mp=out/"dry_run_manifest.json"; mp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8"); print(f"Dry run completed. Manifest: {mp}")

def main():
    p=argparse.ArgumentParser(description="Offline VLM skill annotation pipeline")
    p.add_argument("--mode",required=True,choices=["first_demo","with_template","export_frame_labels","dry_run"]); p.add_argument("--task_name"); p.add_argument("--object_list",nargs="*",default=[]); p.add_argument("--video_path"); p.add_argument("--episode_id"); p.add_argument("--template_path"); p.add_argument("--segments_path"); p.add_argument("--output_dir",required=True); p.add_argument("--vlm_mode",default="mock",choices=["mock","openai_compatible","gemini_compatible","ikuncode_gemini","anthropic_compatible","ikuncode_claude"]); a=p.parse_args()
    if a.mode=="dry_run": run_dry_run(a.output_dir,a.vlm_mode)
    elif a.mode=="first_demo":
        missing=[x for x in ["task_name","video_path","episode_id"] if not getattr(a,x)]
        if missing: p.error(f"first_demo missing required args: {missing}")
        outs=annotate_first_demo(a.task_name,a.object_list,a.video_path,a.episode_id,a.output_dir,a.vlm_mode)
        [print(f"{k}: {v}") for k,v in outs.items()]
    elif a.mode=="with_template":
        missing=[x for x in ["task_name","video_path","episode_id","template_path"] if not getattr(a,x)]
        if missing: p.error(f"with_template missing required args: {missing}")
        outs=annotate_episode_with_template(a.task_name,a.object_list,a.video_path,a.episode_id,a.template_path,a.output_dir,a.vlm_mode)
        [print(f"{k}: {v}") for k,v in outs.items()]
    elif a.mode=="export_frame_labels":
        if not a.segments_path: p.error("export_frame_labels requires --segments_path")
        labels_path,ids_path=export_frame_labels(a.segments_path,a.output_dir); print(f"labels_path: {labels_path}"); print(f"ids_path: {ids_path}")
if __name__=="__main__": main()
