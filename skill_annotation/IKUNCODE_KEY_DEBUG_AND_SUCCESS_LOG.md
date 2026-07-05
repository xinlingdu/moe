# IKunCode key / VLM 运行排查与成功记录

时间：本次会话

## 用户问题

用户已经在 `.sh` 文件中填写 API key，但运行仍然报 `VLM_API_KEY is not set`。

## 实际检查结果

检查了：

- `/home/dxl/MOE/skill_annotation/run_ikuncode_gemini_real_demo.sh`
- `/home/dxl/MOE/skill_annotation/vlm_env_example.sh`
- `/tmp/vlm_env.sh`
- 当前 shell 环境变量

发现两个问题：

1. 用户把 key 写进了 `run_ikuncode_gemini_real_demo.sh`，但该 `export VLM_API_KEY=...` 位于 `if [[ -z "${VLM_API_KEY:-}" ]]` 检查之后，所以脚本先检查、后赋值，导致误报 key 不存在。
2. 该 key 实际属于 IKunCode `Claude Code-稳定` 分组，而不是 Gemini 分组。用 `ikuncode_gemini` 调用时，IKunCode 返回：

```text
No available channel for model gemini-3-flash-preview under group Claude Code-稳定
```

## 修改了什么

- 将 `run_ikuncode_gemini_real_demo.sh` 中的 key export 移到检查之前。
- 为 pipeline 新增 `ikuncode_claude` / `anthropic_compatible` 模式。
- 修改 `vlm_client.py`，支持 Anthropic Messages API：
  - endpoint: `https://api.ikuncode.cc/v1/messages`
  - header: `x-api-key`
  - 图片输入格式：Anthropic `image` + `base64`
  - 自动解析 Claude 返回的 ```json fenced block。
- 修改 CLI choices：
  - `run_skill_annotation.py`
  - `annotate_first_demo.py`
  - `annotate_episode_with_template.py`
  - `test_vlm_connection.py`
- 将 runner 默认模型改为：

```bash
VLM_MODEL_NAME=claude-sonnet-4-6
--vlm_mode ikuncode_claude
```

## 实际运行结果

成功运行：

```bash
/home/dxl/MOE/skill_annotation/run_ikuncode_gemini_real_demo.sh
```

连接测试成功：

```text
Mode: ikuncode_claude
Endpoint: https://api.ikuncode.cc/v1/messages
Model: claude-sonnet-4-6
Images attached: 4
Parsed JSON OK
```

真实 first_demo annotation 成功生成：

```text
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/skill_template.json
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/libero_demo_000001_skill_segments.json
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/libero_demo_000001_frame_labels.json
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/libero_demo_000001_skill_ids.npy
```

验证结果：

```text
fps: 10.0
duration: 12.0
total_frames: 120
num_segments: 5
skill_ids.npy shape: (120,)
unique skill ids: [0, 1, 2, 3, 4]
```

生成的 skill segments：

```text
0: [0.0, 2.5] approach cup
1: [2.5, 5.0] grasp cup
2: [5.0, 8.0] lift cup
3: [8.0, 10.5] move cup above plate
4: [10.5, 12.0] place cup on plate
```

## 安全提醒

当前仓库脚本中包含用户手动写入的真实 key。建议后续把 key 从仓库文件移除，改用运行前在 shell 中执行 `export VLM_API_KEY=...`。
