# VLM 配置更新记录

时间：本次会话

## 实际运行了什么

- 阅读了 `skill_annotation/vlm_client.py` 和 `skill_annotation/README.md`，确认 mock VLM 与 openai-compatible VLM 的实现方式。
- 修改了 `skill_annotation/vlm_client.py`，增强真实 VLM 配置兼容性。
- 新增了 `skill_annotation/vlm_env_example.sh`，作为真实 VLM 环境变量模板，不包含真实 API key。
- 新增了 `skill_annotation/test_vlm_connection.py`，用于在正式跑 annotation 前 smoke-test OpenAI-compatible VLM endpoint。
- 更新了 `skill_annotation/README.md` 中的 OpenAI-compatible VLM 配置说明。

## 修改了什么

### `vlm_client.py`

- `mock` 模式仍然直接返回本地构造的 JSON，不调用外部 API。
- `openai_compatible` 模式现在支持：
  - `VLM_BASE_URL` 可以是 `/v1` base URL，也可以是完整 `/chat/completions` endpoint；
  - 可通过 `VLM_USE_RESPONSE_FORMAT=0` 关闭 `response_format={"type":"json_object"}`；
  - 可通过 `VLM_SEND_IMAGES=0` 临时关闭图像输入；
  - 可通过 `VLM_IMAGE_DETAIL=low/high/auto` 设置 image detail；
  - HTTP 400 时给出更明确排错提示。

### `vlm_env_example.sh`

包含真实 VLM 所需变量模板：

- `VLM_API_KEY`
- `VLM_BASE_URL`
- `VLM_MODEL_NAME`
- `VLM_MAX_FRAMES`
- `VLM_JPEG_QUALITY`
- `VLM_IMAGE_DETAIL`
- `VLM_USE_RESPONSE_FORMAT`
- `VLM_SEND_IMAGES`

### `test_vlm_connection.py`

用于先验证 provider/model/key 是否可用，再跑完整 skill annotation。

## 结果

- 代码已通过 `python -m compileall skill_annotation` 验证。
- 没有写入真实 API key。
- 真实 VLM 仍需要用户提供准确的 provider base URL、vision-capable model name 和 API key，才能实际调用。
