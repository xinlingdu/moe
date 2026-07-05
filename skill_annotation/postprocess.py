
from __future__ import annotations
import json, warnings
from copy import deepcopy
from typing import Any, Dict, Mapping, Tuple

class SkillAnnotationError(ValueError): pass

def parse_vlm_json(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict): return deepcopy(raw)
    if not isinstance(raw, str): raise SkillAnnotationError(f"VLM output must be dict or JSON string, got {type(raw).__name__}")
    text=raw.strip()
    try: return json.loads(text)
    except json.JSONDecodeError:
        start=text.find("{"); end=text.rfind("}")+1
        if start>=0 and end>start: return json.loads(text[start:end])
        raise SkillAnnotationError("VLM output is not valid JSON")

def normalize_skill_segments(raw: Any, task_name: str, duration: float, template: Mapping[str,str] | None=None, min_duration_warning: float=0.1) -> Tuple[Dict[str,Any], list[str]]:
    if duration <= 0: raise SkillAnnotationError(f"Video duration must be positive, got {duration}")
    data=parse_vlm_json(raw)
    if "task_skill_count" not in data or "skill_details" not in data: raise SkillAnnotationError("VLM JSON must contain task_skill_count and skill_details")
    details=data["skill_details"]
    if not isinstance(details, list) or not details: raise SkillAnnotationError("skill_details must be a non-empty list")
    warn=[]
    if int(data["task_skill_count"]) != len(details): warn.append("task_skill_count does not match skill_details length; using skill_details length")
    template_desc=None
    if template is not None:
        template_desc=[template[str(i)] for i in sorted(int(k) for k in template.keys())]
        if len(template_desc)!=len(details): raise SkillAnnotationError(f"Template has {len(template_desc)} skills but VLM returned {len(details)} skills")
    norm=[]; prev_end=0.0
    for i,item in enumerate(details):
        if not isinstance(item, dict): raise SkillAnnotationError(f"skill_details[{i}] must be an object")
        for field in ("skill_number","temporal_boundary","description"):
            if field not in item: raise SkillAnnotationError(f"skill_details[{i}] missing required field: {field}")
        b=item["temporal_boundary"]
        if not (isinstance(b, list) and len(b)==2): raise SkillAnnotationError(f"skill_details[{i}].temporal_boundary must be [start, end]")
        try: start,end=float(b[0]),float(b[1])
        except Exception as exc: raise SkillAnnotationError(f"skill_details[{i}].temporal_boundary must be numeric") from exc
        if i==0 and abs(start)>1e-9: warn.append(f"Corrected first skill start from {start} to 0.0"); start=0.0
        elif i>0 and abs(start-prev_end)>1e-9: warn.append(f"Corrected skill {i+1} start from {start} to previous end {prev_end}"); start=prev_end
        if i==len(details)-1 and abs(end-duration)>1e-9: warn.append(f"Corrected last skill end from {end} to video duration {duration}"); end=float(duration)
        if end <= start: raise SkillAnnotationError(f"Unsafe temporal boundary after correction for skill {i+1}: [{start}, {end}]")
        desc=str(item["description"]).strip()
        if not desc: raise SkillAnnotationError(f"skill_details[{i}] has empty description")
        if template_desc is not None and desc != template_desc[i]:
            warn.append(f"Replaced VLM description for skill {i+1}: {desc!r} -> {template_desc[i]!r}"); desc=template_desc[i]
        norm.append({"skill_number":i+1,"skill_id":i,"temporal_boundary":[round(start,6),round(end,6)],"description":desc})
        prev_end=end
    i=0
    while i < len(norm):
        s,e=norm[i]["temporal_boundary"]
        if e-s < min_duration_warning and len(norm)>1:
            warn.append(f"Skill {i+1} shorter than {min_duration_warning}s: [{s}, {e}]")
            if template_desc is None:
                if i>0: norm[i-1]["temporal_boundary"][1]=e; del norm[i]; continue
                else: norm[1]["temporal_boundary"][0]=s; del norm[i]; continue
        i+=1
    for i,seg in enumerate(norm):
        seg["skill_number"]=i+1; seg["skill_id"]=i
        seg["temporal_boundary"][0]=0.0 if i==0 else norm[i-1]["temporal_boundary"][1]
        if i==len(norm)-1: seg["temporal_boundary"][1]=round(float(duration),6)
        if seg["temporal_boundary"][1] <= seg["temporal_boundary"][0]: raise SkillAnnotationError(f"Invalid segment after final normalization: {seg}")
    for m in warn: warnings.warn(m)
    return {"task_name":task_name,"task_skill_count":len(norm),"skill_details":norm}, warn

def build_skill_template(task_name: str, normalized_segments: Dict[str,Any]) -> Dict[str,Any]:
    return {"task_name":task_name,"skill_texts":{str(s["skill_id"]):s["description"] for s in normalized_segments["skill_details"]}}

def load_skill_template(path) -> Dict[str,str]:
    with open(path,"r",encoding="utf-8") as f: data=json.load(f)
    if "skill_texts" not in data or not isinstance(data["skill_texts"], dict): raise SkillAnnotationError(f"Template file must contain skill_texts dict: {path}")
    return {str(k):str(v) for k,v in data["skill_texts"].items()}
