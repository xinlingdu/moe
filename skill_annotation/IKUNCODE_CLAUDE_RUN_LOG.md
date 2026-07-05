# IKunCode Claude VLM 真实运行记录

时间：本次会话

## 检查结果

用户在 `skill_annotation/run_ikuncode_gemini_real_demo.sh` 中填写了 API key，但脚本一开始先检查 `VLM_API_KEY` 是否存在，后面才 export 用户填写的 key，因此会报：

```text
ERROR: VLM_API_KEY is not set
```

已修复：把用户填写的 `export VLM_API_KEY=...` 移到检查之前。日志中不记录真实 key。

## 第二个问题

修复 key 位置后，使用 Gemini 模式运行时，IKunCode 返回：

```text
No available channel for model gemini-3-flash-preview under group Claude Code-稳定
```

说明当前 key 属于 `Claude Code-稳定` 分组，不是 Gemini 分组。因此不能用 `--vlm_mode ikuncode_gemini` + `gemini-3-flash-preview`。

## 处理方式

已新增并使用 `ikuncode_claude` / `anthropic_compatible` 模式：

- endpoint: `https://api.ikuncode.cc/v1/messages`
- model: `claude-sonnet-4-6`
- image input: Anthropic messages API 的 base64 image block

并将 runner 改为默认使用 Claude：

```bash
--vlm_mode ikuncode_claude
VLM_MODEL_NAME=claude-sonnet-4-6
VLM_BASE_URL=https://api.ikuncode.cc
```

## 实际运行结果

连接测试成功，返回合法 JSON。

真实视频 first_demo annotation 已成功运行，输出目录：

```text
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/
```

本次输出文件：

```text
skill_template.json
libero_demo_000001_skill_segments.json
libero_demo_000001_frame_labels.json
libero_demo_000001_skill_ids.npy
libero_demo_000001_first_demo_prompt.txt
libero_demo_000001_raw_vlm_response.json
```

## 验证摘要

```text
fps: 10.0
duration: 12.0
total_frames: 120
num_segments: 5
skill_ids shape: (120,)
unique skill ids: [0, 1, 2, 3, 4]
```

模型生成的 segments：

```text
0: [0.0, 2.5] approach cup
1: [2.5, 5.0] grasp cup
2: [5.0, 8.0] lift cup
3: [8.0, 10.5] move cup above plate
4: [10.5, 12.0] place cup on plate
```

## 注意

`run_ikuncode_gemini_real_demo.sh` 文件名历史上带 gemini，但现在脚本内部已改成 Claude 模式以匹配当前 key 分组。后续可以重命名为 `run_ikuncode_claude_real_demo.sh`。
