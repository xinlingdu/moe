# IKunCode Gemini runner 执行记录

时间：本次会话

## 实际运行了什么

- 新增脚本：`/home/dxl/MOE/skill_annotation/run_ikuncode_gemini_real_demo.sh`
- 该脚本默认配置：
  - `VLM_BASE_URL=https://api.ikuncode.cc`
  - `VLM_MODEL_NAME=gemini-3-flash-preview`
  - `VLM_MAX_FRAMES=4`
  - `VLM_JPEG_QUALITY=70`
  - `VLM_SEND_IMAGES=1`
- 脚本会先运行 `test_vlm_connection.py --vlm_mode ikuncode_gemini`，连接成功后再运行真实 `first_demo` annotation。
- 已执行 `chmod +x /home/dxl/MOE/skill_annotation/run_ikuncode_gemini_real_demo.sh`。
- 已尝试运行该脚本。

## 结果

当前 shell 环境里没有可用的 `VLM_API_KEY`，所以脚本按预期停止：

```text
ERROR: VLM_API_KEY is not set.
```

## 下一步

在终端中先执行：

```bash
export VLM_API_KEY='<你的 IKunCode Gemini 分组 key>'
```

然后运行：

```bash
/home/dxl/MOE/skill_annotation/run_ikuncode_gemini_real_demo.sh
```

注意：不要把真实 key 写进仓库文件，也不要提交到 git。
