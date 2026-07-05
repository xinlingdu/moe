
from __future__ import annotations
import base64, json, os, re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping
from urllib import request, error, parse

GEMINI_MODES = {"gemini_compatible", "ikuncode_gemini"}
ANTHROPIC_MODES = {"anthropic_compatible", "ikuncode_claude"}

@dataclass
class VLMClient:
    mode: str = "mock"

    def segment_first_demo(self, prompt: str, video_path: str | None, task_name: str, duration: float) -> Dict[str, Any]:
        if self.mode == "mock":
            return mock_first_demo_response(task_name)
        if self.mode in GEMINI_MODES:
            return self._gemini_compatible_call(prompt, video_path)
        if self.mode in ANTHROPIC_MODES:
            return self._anthropic_compatible_call(prompt, video_path)
        return self._openai_compatible_call(prompt, video_path)

    def segment_with_template(self, prompt: str, video_path: str | None, task_name: str, duration: float, skill_template: Mapping[str, str]) -> Dict[str, Any]:
        if self.mode == "mock":
            return mock_template_response(task_name, skill_template)
        if self.mode in GEMINI_MODES:
            return self._gemini_compatible_call(prompt, video_path)
        if self.mode in ANTHROPIC_MODES:
            return self._anthropic_compatible_call(prompt, video_path)
        return self._openai_compatible_call(prompt, video_path)

    def _openai_compatible_call(self, prompt: str, video_path: str | None) -> Dict[str, Any]:
        api_key=os.environ.get("VLM_API_KEY"); base_url=os.environ.get("VLM_BASE_URL"); model=os.environ.get("VLM_MODEL_NAME")
        if not api_key or not base_url or not model:
            raise RuntimeError("openai_compatible VLM mode requires VLM_API_KEY, VLM_BASE_URL, and VLM_MODEL_NAME. Use --vlm_mode mock first to test the pipeline.")
        endpoint = resolve_chat_completions_endpoint(base_url)
        send_images = os.environ.get("VLM_SEND_IMAGES", "1") not in {"0", "false", "False"}
        image_detail = os.environ.get("VLM_IMAGE_DETAIL")
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if video_path and send_images:
            for uri in sample_video_as_data_urls(video_path):
                image_url: dict[str, Any] = {"url": uri}
                if image_detail:
                    image_url["detail"] = image_detail
                content.append({"type": "image_url", "image_url": image_url})
        payload={"model":model,"messages":[{"role":"user","content":content}],"temperature":0.0}
        if os.environ.get("VLM_USE_RESPONSE_FORMAT", "1") not in {"0", "false", "False"}:
            payload["response_format"]={"type":"json_object"}
        req=request.Request(endpoint,data=json.dumps(payload).encode(),headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"},method="POST")
        try:
            with request.urlopen(req,timeout=180) as resp: body=json.loads(resp.read().decode())
        except error.HTTPError as exc:
            body = exc.read().decode(errors='replace')
            hint = ""
            if exc.code == 400:
                hint = "\nHint: verify VLM_BASE_URL/VLM_MODEL_NAME. Some providers also require VLM_USE_RESPONSE_FORMAT=0 or do not support base64 image_url payloads."
            raise RuntimeError(f"VLM API HTTP error {exc.code}: {body}{hint}") from exc
        response_content=body.get("choices", [{}])[0].get("message", {}).get("content")
        if isinstance(response_content, dict): return response_content
        return parse_json_text(str(response_content), "VLM response")

    def _gemini_compatible_call(self, prompt: str, video_path: str | None) -> Dict[str, Any]:
        api_key=os.environ.get("VLM_API_KEY"); base_url=os.environ.get("VLM_BASE_URL"); model=os.environ.get("VLM_MODEL_NAME")
        if not api_key or not base_url or not model:
            raise RuntimeError("gemini_compatible VLM mode requires VLM_API_KEY, VLM_BASE_URL, and VLM_MODEL_NAME. For IKunCode try VLM_BASE_URL=https://api.ikuncode.cc and VLM_MODEL_NAME=gemini-3-flash-preview.")
        endpoint = resolve_gemini_generate_content_endpoint(base_url, model, api_key)
        parts: list[dict[str, Any]] = [{"text": prompt}]
        if video_path and os.environ.get("VLM_SEND_IMAGES", "1") not in {"0", "false", "False"}:
            for uri in sample_video_as_data_urls(video_path):
                _, b64 = uri.split(",", 1)
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
        payload={"contents":[{"role":"user","parts":parts}],"generationConfig":{"temperature":0.0,"responseMimeType":"application/json"}}
        req=request.Request(endpoint,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json","x-goog-api-key":api_key,"User-Agent":"google-generative-ai-python/0.8.0"},method="POST")
        try:
            with request.urlopen(req,timeout=180) as resp: body=json.loads(resp.read().decode())
        except error.HTTPError as exc:
            body = exc.read().decode(errors='replace')
            raise RuntimeError(f"Gemini-compatible VLM API HTTP error {exc.code}: {body}\nHint: for IKunCode, verify the token group is Gemini, VLM_BASE_URL=https://api.ikuncode.cc, and VLM_MODEL_NAME exists in Model Square.") from exc
        parts_out = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts_out if isinstance(part, dict))
        return parse_json_text(text, "Gemini-compatible VLM response")

    def _anthropic_compatible_call(self, prompt: str, video_path: str | None) -> Dict[str, Any]:
        api_key=os.environ.get("VLM_API_KEY"); base_url=os.environ.get("VLM_BASE_URL"); model=os.environ.get("VLM_MODEL_NAME")
        if not api_key or not base_url or not model:
            raise RuntimeError("anthropic_compatible VLM mode requires VLM_API_KEY, VLM_BASE_URL, and VLM_MODEL_NAME. For IKunCode Claude token try VLM_BASE_URL=https://api.ikuncode.cc and VLM_MODEL_NAME=claude-sonnet-4-6.")
        endpoint = resolve_anthropic_messages_endpoint(base_url)
        content: list[dict[str, Any]] = [{"type":"text","text":prompt}]
        if video_path and os.environ.get("VLM_SEND_IMAGES", "1") not in {"0", "false", "False"}:
            for uri in sample_video_as_data_urls(video_path):
                _, b64 = uri.split(",", 1)
                content.append({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":b64}})
        payload={"model":model,"max_tokens":int(os.environ.get("VLM_MAX_TOKENS","2048")),"temperature":0.0,"messages":[{"role":"user","content":content}]}
        headers={"Content-Type":"application/json","x-api-key":api_key,"anthropic-version":os.environ.get("ANTHROPIC_VERSION","2023-06-01"),"User-Agent":"anthropic-python/0.40.0"}
        req=request.Request(endpoint,data=json.dumps(payload).encode(),headers=headers,method="POST")
        try:
            with request.urlopen(req,timeout=180) as resp: body=json.loads(resp.read().decode())
        except error.HTTPError as exc:
            body = exc.read().decode(errors='replace')
            raise RuntimeError(f"Anthropic-compatible VLM API HTTP error {exc.code}: {body}\nHint: for IKunCode, verify the token group supports Claude messages and VLM_MODEL_NAME exists in Model Square.") from exc
        text="".join(block.get("text","") for block in body.get("content",[]) if isinstance(block,dict) and block.get("type")=="text")
        return parse_json_text(text, "Anthropic-compatible VLM response")

def parse_json_text(text: str, label: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped, flags=re.IGNORECASE)
    if fence:
        stripped = fence.group(1).strip()
    else:
        start = stripped.find("{"); end = stripped.rfind("}")
        if start >= 0 and end > start:
            stripped = stripped[start:end+1]
    try:
        return json.loads(stripped)
    except Exception as exc:
        raise RuntimeError(f"{label} content is not valid JSON: {text[:500]}") from exc

def resolve_chat_completions_endpoint(base_url: str) -> str:
    raw = base_url.rstrip("/")
    if raw.endswith("/chat/completions"):
        return raw
    return raw + "/chat/completions"

def resolve_gemini_generate_content_endpoint(base_url: str, model: str, api_key: str) -> str:
    raw = base_url.rstrip("/")
    if raw.endswith(":generateContent"):
        endpoint = raw
    elif raw.endswith("/v1beta/models"):
        endpoint = f"{raw}/{model}:generateContent"
    else:
        endpoint = f"{raw}/v1beta/models/{model}:generateContent"
    sep = "&" if "?" in endpoint else "?"
    return endpoint + sep + "key=" + parse.quote(api_key)

def resolve_anthropic_messages_endpoint(base_url: str) -> str:
    raw = base_url.rstrip("/")
    if raw.endswith("/v1/messages"):
        return raw
    return raw + "/v1/messages"


def sample_video_as_data_urls(video_path: str | Path) -> list[str]:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video path does not exist: {path}")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to sample video frames for VLM image input") from exc
    max_frames = int(os.environ.get("VLM_MAX_FRAMES", "8"))
    jpeg_quality = int(os.environ.get("VLM_JPEG_QUALITY", "75"))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for VLM frame sampling: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release(); raise RuntimeError(f"Invalid frame count for VLM frame sampling: {path}")
    indices = [round(i * (total - 1) / max(max_frames - 1, 1)) for i in range(max_frames)]
    data_urls: list[str] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            continue
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        data_urls.append(f"data:image/jpeg;base64,{b64}")
    cap.release()
    if not data_urls:
        raise RuntimeError(f"No frames could be sampled from video: {path}")
    return data_urls


def mock_first_demo_response(task_name: str) -> Dict[str, Any]:
    return {"task_name": task_name, "task_skill_count": 5, "skill_details": [
        {"skill_number":1,"temporal_boundary":[0.1,1.5],"description":"approach cup"},
        {"skill_number":2,"temporal_boundary":[1.6,3.0],"description":"grasp cup"},
        {"skill_number":3,"temporal_boundary":[3.0,5.5],"description":"move cup to plate"},
        {"skill_number":4,"temporal_boundary":[5.5,7.0],"description":"place cup on plate"},
        {"skill_number":5,"temporal_boundary":[7.0,7.8],"description":"release cup"}]}

def mock_template_response(task_name: str, skill_template: Mapping[str, str]) -> Dict[str, Any]:
    ordered=[skill_template[str(i)] for i in sorted(int(k) for k in skill_template.keys())]
    bounds=[[0.2,1.4],[1.5,2.8],[2.9,5.4],[5.4,6.9],[6.9,7.6]]
    if len(ordered)!=len(bounds):
        step=8.0/max(len(ordered),1); bounds=[[i*step,(i+1)*step] for i in range(len(ordered))]
    return {"task_name":task_name,"task_skill_count":len(ordered),"skill_details":[{"skill_number":i+1,"temporal_boundary":bounds[i],"description":d} for i,d in enumerate(ordered)]}

def get_vlm_client(mode: str) -> VLMClient:
    supported={"mock","openai_compatible","gemini_compatible","ikuncode_gemini","anthropic_compatible","ikuncode_claude"}
    if mode not in supported: raise ValueError(f"Unsupported vlm_mode: {mode}")
    return VLMClient(mode)
