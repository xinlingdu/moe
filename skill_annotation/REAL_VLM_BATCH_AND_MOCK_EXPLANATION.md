# 真实 VLM 多样本测试与 mock dry_run 说明

时间：本次会话

## 本次实际修改

1. 将误导性的 runner 文件名从：
   `skill_annotation/run_ikuncode_gemini_real_demo.sh`
   改为：
   `skill_annotation/run_ikuncode_claude_real_demo.sh`

2. 将误导性的输出目录从：
   `annotations/libero_real_video_ikuncode_gemini/`
   改为：
   `annotations/libero_real_video_ikuncode_claude/`

3. 清理 runner 内部文案，使其明确使用：
   - `--vlm_mode ikuncode_claude`
   - `VLM_BASE_URL=https://api.ikuncode.cc`
   - `VLM_MODEL_NAME=claude-sonnet-4-6`

4. 出于安全原因，已从 runner 文件中移除硬编码 API key。运行前需要在 shell 中设置：

```bash
export VLM_API_KEY="你的 IKunCode Claude token"
```

## 多样本真实数据测试

从原始 LeRobot LIBERO 长视频：

```text
data/lerobot_libero_sample/demo_000001_image.mp4
```

切出了 3 个 12 秒真实视频 clip：

```text
data/lerobot_libero_sample/test_clips/libero_clip_000_012s.mp4
data/lerobot_libero_sample/test_clips/libero_clip_060_072s.mp4
data/lerobot_libero_sample/test_clips/libero_clip_120_132s.mp4
```

每个 clip 均为：

```text
fps: 10.0
frames: 120
duration: 12.0 seconds
```

使用真实 IKunCode Claude VLM 运行 first_demo annotation，输出目录：

```text
annotations/real_vlm_batch_ikuncode_claude/clip_000/
annotations/real_vlm_batch_ikuncode_claude/clip_060/
annotations/real_vlm_batch_ikuncode_claude/clip_120/
```

## 测试结果摘要

### clip_000

```text
0: [0.0, 3.0] approach cup
1: [3.0, 6.0] grasp cup
2: [6.0, 9.0] move cup to plate
3: [9.0, 12.0] place cup on plate
```

### clip_060

```text
0: [0.0, 2.5] approach cup
1: [2.5, 5.0] grasp cup
2: [5.0, 8.0] lift cup
3: [8.0, 10.5] move cup over plate
4: [10.5, 12.0] place cup on plate
```

### clip_120

```text
0: [0.0, 3.0] approach cup
1: [3.0, 6.0] grasp cup
2: [6.0, 9.5] move cup to plate
3: [9.5, 12.0] place cup on plate
```

每个输出均包含：

```text
skill_template.json
*_skill_segments.json
*_frame_labels.json
*_skill_ids.npy
*_first_demo_prompt.txt
*_raw_vlm_response.json
```

## mock dry_run 是什么

`--vlm_mode mock` 不调用任何外部模型，也不看真实视频。它直接调用 `skill_annotation/vlm_client.py` 中的两个本地函数：

```python
mock_first_demo_response(task_name)
mock_template_response(task_name, skill_template)
```

这些函数返回手写的 JSON，例如包含：

```text
approach cup
grasp cup
move cup to plate
place cup on plate
release cup
```

并故意设置一些轻微错误边界，例如第一段从 `0.1` 开始、相邻边界有 `1.5/1.6` 的小 gap、最后一段不到视频结尾。这样可以测试 `postprocess.py` 是否能修正边界并生成 frame-level label。

`--mode dry_run` 不需要真实 mp4，因为它使用 `video_utils.mock_video_metadata()`，固定假设：

```text
fps = 30.0
total_frames = 240
duration = 8.0
```

因此 dry_run 的作用只是测试 pipeline 文件写出、postprocess 和 frame label export，不评估真实语义质量。
