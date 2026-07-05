# IKunCode VLM 配置更新记录

时间：本次会话

## 实际运行了什么

- 访问并读取了 IKunCode 文档页面：
  - `https://docs.ikuncode.cc/zh/guide/create-key`
  - `https://docs.ikuncode.cc/zh/guide/model-selection`
  - `https://docs.ikuncode.cc/zh/apps/cherry-studio`
  - `https://docs.ikuncode.cc/zh/deploy/codex`
  - `https://docs.ikuncode.cc/zh/deploy/gemini-cli`
- 从文档中确认：
  - IKunCode Key 需要在「令牌管理」创建；
  - 模型名必须从「模型广场」选择，不要自己拼；
  - Gemini 分组支持图片识别，模型如 `gemini-3-flash-preview`、`gemini-3-pro-preview`；
  - Gemini API base URL 文档中使用 `https://api.ikuncode.cc`；
  - CodeX/GPT 风格 base URL 文档中使用 `https://api.ikuncode.cc/v1`。

## 修改了什么

- 修改 `skill_annotation/vlm_client.py`：
  - 保留原来的 `mock` 和 `openai_compatible`；
  - 新增 `gemini_compatible` / `ikuncode_gemini` 模式；
  - Gemini 模式会把视频采样帧转成 Gemini `inline_data` 图片输入；
  - Gemini endpoint 自动解析为：`{VLM_BASE_URL}/v1beta/models/{VLM_MODEL_NAME}:generateContent?key=...`。
- 修改 `skill_annotation/run_skill_annotation.py`、`annotate_first_demo.py`、`annotate_episode_with_template.py`：
  - CLI `--vlm_mode` 新增 `gemini_compatible` 和 `ikuncode_gemini`。
- 修改 `skill_annotation/test_vlm_connection.py`：
  - 支持 `--vlm_mode ikuncode_gemini` 连接测试。
- 修改 `skill_annotation/vlm_env_example.sh`：
  - 默认示例改成 IKunCode Gemini 推荐配置。
- 更新 `skill_annotation/README.md`：
  - 增加 IKunCode Gemini 配置与测试命令。

## 推荐配置

用于当前 video -> VLM skill segmentation 任务，优先使用：

```bash
export VLM_API_KEY="你的 IKunCode Gemini 分组 key"
export VLM_BASE_URL="https://api.ikuncode.cc"
export VLM_MODEL_NAME="gemini-3-flash-preview"
```

运行时使用：

```bash
--vlm_mode ikuncode_gemini
```

## 验证结果

已运行：

```bash
python -m compileall skill_annotation
```

结果：Python 编译通过。
