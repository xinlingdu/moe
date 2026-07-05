
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np

def segments_to_frame_labels(segments: Dict[str,Any]) -> Tuple[Dict[str,Any], np.ndarray]:
    fps=float(segments["fps"]); total_frames=int(segments["total_frames"]); details=segments["skill_details"]
    ids=np.full(total_frames,-1,dtype=np.int64); frame_labels=[]
    for frame_idx in range(total_frames):
        t=frame_idx/fps; selected=None
        for j,seg in enumerate(details):
            start,end=[float(x) for x in seg["temporal_boundary"]]; is_last=j==len(details)-1
            if (t>=start and t<end) or (is_last and t<=end): selected=seg; break
        if selected is None: raise ValueError(f"No skill segment covers frame {frame_idx} at time {t:.6f}")
        sid=int(selected["skill_id"]); ids[frame_idx]=sid
        frame_labels.append({"frame_idx":frame_idx,"time":round(t,6),"skill_id":sid,"skill":selected["description"]})
    return {"episode_id":segments["episode_id"],"fps":fps,"total_frames":total_frames,"frame_labels":frame_labels}, ids

def export_frame_labels(segments_path: str | Path, output_dir: str | Path | None=None) -> Tuple[Path,Path]:
    segments_path=Path(segments_path)
    if not segments_path.exists(): raise FileNotFoundError(f"Segments JSON does not exist: {segments_path}")
    with open(segments_path,"r",encoding="utf-8") as f: segments=json.load(f)
    labels,ids=segments_to_frame_labels(segments); out=Path(output_dir) if output_dir else segments_path.parent; out.mkdir(parents=True,exist_ok=True)
    eid=segments["episode_id"]; labels_path=out/f"{eid}_frame_labels.json"; ids_path=out/f"{eid}_skill_ids.npy"
    with open(labels_path,"w",encoding="utf-8") as f: json.dump(labels,f,indent=2,ensure_ascii=False)
    np.save(ids_path,ids); return labels_path,ids_path

def main():
    p=argparse.ArgumentParser(); p.add_argument("--segments_path",required=True); p.add_argument("--output_dir",default=None); a=p.parse_args()
    print(export_frame_labels(a.segments_path,a.output_dir))
if __name__=="__main__": main()
