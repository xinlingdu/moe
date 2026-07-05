# IKunCode key / runner 排查记录

时间：本次会话

## 发现的问题

1. 用户把 API key 写进了 `skill_annotation/run_ikuncode_gemini_real_demo.sh`，但 key 的 `export VLM_API_KEY=...` 位于脚本的检查逻辑之后：

```bash
if [[ -z "${VLM_API_KEY:-}" ]]; then
  ... exit 2
fi
```

因此脚本会先检查环境变量为空，然后直接退出，后面的 key export 根本没有执行。

2. 修复顺序后，使用 `ikuncode_gemini` 测试时返回：

```text
No available channel for model gemini-3-flash-preview under group Claude Code-稳定
```

这说明当前 key 不是 Gemini 分组 key，而是 Claude Code-稳定分组 key。

3. 改用 IKunCode Claude Messages API 后，连接测试成功。

## 实际修改

- 调整 `run_ikuncode_gemini_real_demo.sh` 中 `VLM_API_KEY` 的位置，使其在检查之前生效。
- 新增/启用 `ikuncode_claude` / `anthropic_compatible` 模式：
  - endpoint: `https://api.ikuncode.cc/v1/messages`
  - default model: `claude-sonnet-4-6`
  - image input: Anthropic `base64` image content block
- 更新 CLI 允许：
  - `--vlm_mode ikuncode_claude`
  - `--vlm_mode anthropic_compatible`
- 更新 runner 默认使用 Claude key 对应的模型。

## 运行结果

连接测试成功：

```text
Mode: ikuncode_claude
Endpoint: https://api.ikuncode.cc/v1/messages
Model: claude-sonnet-4-6
Images attached: 4
Parsed JSON OK
```

真实 first_demo annotation 成功输出：

```text
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/skill_template.json
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/libero_demo_000001_skill_segments.json
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/libero_demo_000001_frame_labels.json
/home/dxl/MOE/annotations/libero_real_video_ikuncode_gemini/libero_demo_000001_skill_ids.npy
```

## 输出摘要

视频 metadata：

```text
fps: 10.0
duration: 12.0
total_frames: 120
```

生成 5 个 skill：

```text
0: approach cup          [0.0, 2.5]
1: grasp cup             [2.5, 5.0]
2: lift cup              [5.0, 8.0]
3: move cup above plate  [8.0, 10.5]
4: place cup on plate    [10.5, 12.0]
```

`skill_ids.npy` shape 为 `(120,)`，包含 skill id `[0,1,2,3,4]`。

## 安全提醒

当前 key 被写在 runner 脚本里，这不安全。建议后续改为：

```bash
export VLM_API_KEY="..."
/home/dxl/MOE/skill_annotation/run_ikuncode_gemini_real_demo.sh
```

并从脚本中删除真实 key。
