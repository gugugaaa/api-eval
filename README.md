# 外部 API 评测

`api_responses_eval.py` 用 OpenAI-compatible `/v1/responses` 做 zero-shot，固定 `detailed` prompt。它读取 `test_dataset/*.jsonl`，从 `<response>` 提取自然语言回复，从标签提取情绪和策略。

## 配置与试跑

`.env` 只放服务商连接信息：

```dotenv
BASE_URL=https://api.example.com/v1
API_KEY=...
MODEL=...
```

`config.yaml` 控制 `rpm`、`concurrency`、`video_max_pixels`、`fps_max_frames`、`max_output_tokens` 和温度。默认试跑每个数据集取 30 条，合计最多 90 条：

```powershell
cd E:\LearnProjects\vllm-local-workspace\外部评测
\.venv\Scripts\python.exe .\api_responses_eval.py run --limit 30
\.venv\Scripts\python.exe .\api_responses_eval.py export
```

Responses 返回的输入、缓存输入、输出和 reasoning token 会分列记录。这里仅使用服务商响应体里的 token 数，不计算费用。成功结果会被 SQLite 复用，失败项下次自动重试。

## 多模态与思考

WAV 音频通过 `input_audio` 发送。视频以 `ffprobe` 读取时长，再用 ffmpeg 均匀抽取 4 帧；每帧等比缩放且总像素不超过 50,176，与原 `VIDEO_MAX_PIXELS` 上限一致。帧数可在 YAML 中设置。输入图像由 Responses API 以 `input_image` 接收。当前配置模型的 OpenRouter endpoint 返回 `No endpoints found that support input audio`，所以完整 AvaMERG 评测暂时无法运行；`--no-audio` 和 `--text-only` 仅用于能力诊断，不能当作完整评测结果。

请求固定携带 `reasoning: {"effort":"none"}`。返回中的 reasoning token 数和 reasoning item 会写入 SQLite/预测导出；`thinking_disabled_confirmed` 只有在 reasoning token 为零且没有 reasoning item 时才为 true。若服务商忽略该参数或仍返回 reasoning，该标记为 false。

## SQLite

- `runs`：模型与生成参数，使用配置哈希标识兼容的一次评测设置。
- `responses`：每 run/sample 一行，保存 prompt 哈希、请求摘要、原始响应/文本、状态和错误、输入/缓存输入/输出/总/reasoning tokens、思考关闭确认、延迟及更新时间。WAL 支持增量写入。

评分字段可从响应正文和源 JSONL 重算，不另存一份重复指标数据。API key 不写入数据库。
