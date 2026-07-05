
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib import error, request

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from vlm_client import (  # noqa: E402
    parse_json_text,
    resolve_anthropic_messages_endpoint,
    resolve_chat_completions_endpoint,
    resolve_gemini_generate_content_endpoint,
    sample_video_as_data_urls,
)


def env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) not in {"0", "false", "False"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test a VLM endpoint for skill annotation.")
    parser.add_argument("--vlm_mode", default="openai_compatible", choices=["openai_compatible", "gemini_compatible", "ikuncode_gemini", "anthropic_compatible", "ikuncode_claude"])
    parser.add_argument("--video_path", default=None, help="Optional video path. If set, sampled frames are included as image inputs.")
    parser.add_argument("--max_preview_chars", type=int, default=1000)
    args = parser.parse_args()

    api_key = os.environ.get("VLM_API_KEY")
    base_url = os.environ.get("VLM_BASE_URL")
    model = os.environ.get("VLM_MODEL_NAME")
    if not api_key or not base_url or not model:
        raise SystemExit("Missing VLM_API_KEY, VLM_BASE_URL, or VLM_MODEL_NAME.")

    prompt = ('Return only valid JSON: {"task_name":"connection_test","task_skill_count":1,'
              '"skill_details":[{"skill_number":1,"temporal_boundary":[0.0,1.0],'
              '"description":"inspect scene"}]}')

    if args.vlm_mode in {"gemini_compatible", "ikuncode_gemini"}:
        endpoint = resolve_gemini_generate_content_endpoint(base_url, model, api_key)
        parts: list[dict] = [{"text": prompt}]
        if args.video_path and env_flag("VLM_SEND_IMAGES", "1"):
            for uri in sample_video_as_data_urls(args.video_path):
                _, b64 = uri.split(",", 1)
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
        payload: dict = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}}
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key, "User-Agent": "google-generative-ai-python/0.8.0"}
        image_count = len(parts) - 1
        parser_kind = "gemini"
    elif args.vlm_mode in {"anthropic_compatible", "ikuncode_claude"}:
        endpoint = resolve_anthropic_messages_endpoint(base_url)
        content: list[dict] = [{"type":"text","text":prompt}]
        if args.video_path and env_flag("VLM_SEND_IMAGES", "1"):
            for uri in sample_video_as_data_urls(args.video_path):
                _, b64 = uri.split(",", 1)
                content.append({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":b64}})
        payload = {"model": model, "max_tokens": 512, "temperature": 0.0, "messages": [{"role":"user","content":content}]}
        headers = {"Content-Type":"application/json", "x-api-key": api_key, "anthropic-version": os.environ.get("ANTHROPIC_VERSION","2023-06-01"), "User-Agent":"anthropic-python/0.40.0"}
        image_count = len(content) - 1
        parser_kind = "anthropic"
    else:
        endpoint = resolve_chat_completions_endpoint(base_url)
        content: list[dict] = [{"type": "text", "text": prompt}]
        if args.video_path and env_flag("VLM_SEND_IMAGES", "1"):
            image_detail = os.environ.get("VLM_IMAGE_DETAIL")
            for uri in sample_video_as_data_urls(args.video_path):
                image_url = {"url": uri}
                if image_detail:
                    image_url["detail"] = image_detail
                content.append({"type": "image_url", "image_url": image_url})
        payload = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.0}
        if env_flag("VLM_USE_RESPONSE_FORMAT", "1"):
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        image_count = len(content) - 1
        parser_kind = "openai"

    print(f"Mode: {args.vlm_mode}")
    print(f"Endpoint: {endpoint.replace(api_key, '***')}")
    print(f"Model: {model}")
    print(f"Images attached: {image_count}")
    req = request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=180) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code} from VLM endpoint:\n{body}") from exc

    print("Raw response preview:")
    print(raw[: args.max_preview_chars])
    body = json.loads(raw)
    if parser_kind == "gemini":
        parts_out = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        content_out = "".join(part.get("text", "") for part in parts_out if isinstance(part, dict))
    elif parser_kind == "anthropic":
        content_out = "".join(block.get("text", "") for block in body.get("content", []) if isinstance(block, dict) and block.get("type") == "text")
    else:
        content_out = body.get("choices", [{}])[0].get("message", {}).get("content")
    parsed = parse_json_text(content_out, "test VLM response") if isinstance(content_out, str) else content_out
    print("Parsed JSON:")
    print(json.dumps(parsed, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
