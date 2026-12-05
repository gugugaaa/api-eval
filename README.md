# 外部 API 评测

`api_responses_eval.py` 读取 `test_dataset/*.jsonl`，用 OpenAI-compatible `/v1/responses` 做 zero-shot，固定 `detailed` prompt，负责生成、断点续传和导出。`evaluation.py` 统一负责标签解析和评分，旧 `evaluate.py` 已删除。

## ESConv teacher strategy evaluation

`api_esconv_eval.py` labels the existing `reference_response`, with one required
`primary_strategy` and optional `secondary_strategy` / `tertiary_strategy`.
Unused slots are JSON `null`; non-null labels must be distinct and consecutive.
The English prompt is in `prompts/esconv_strategy_en.md`, translated from the
reviewed Chinese draft in `legacy/`. The source emotion label remains known
input, is preserved under `gold.emotion`, and is neither generated nor scored.
Gold strategies never enter the API request. This evaluator is text-only.

It uses the same `.env` connection settings (`BASE_URL` ending in `/v1`) and
`config.yaml` rate, concurrency, sampling, and output-token options as the response
evaluator. CLI options override YAML. `--strategy-max-tokens` defaults to 24 and
is a prompt instruction; only the total output budget is enforced by the API.
No local tokenizer or model is loaded. Requests include `reasoning.effort=none`.

```powershell
.\.venv\Scripts\python.exe .\api_esconv_eval.py run --limit 30
.\.venv\Scripts\python.exe .\api_esconv_eval.py export --limit 30

# Resume all remaining samples, then export the full scope.
.\.venv\Scripts\python.exe .\api_esconv_eval.py run
.\.venv\Scripts\python.exe .\api_esconv_eval.py export
```

The default database is `esconv_checkpoint.sqlite3`, with a single four-column
`annotations(dataset, sample_id, status, result_json)` table and composite primary
key `(dataset, sample_id)`. Each result is immediately upserted and committed using
WAL. Rerunning skips completed API responses and retries request errors. Invalid
JSON, invalid labels, and incomplete responses remain recorded and are not
regenerated. Interruptions preserve committed rows; uncommitted requests may repeat.
One database corresponds to fixed input, model, parameters, and prompt; use a new
`--db` when changing these. The response evaluator's database is incompatible.

`export` writes recorded results in input order, including errors, to
`results/esconv_teacher/predictions.jsonl`, and scores to
`results/esconv_teacher/evaluation.json`. Each JSONL row includes raw `prediction`,
the three parsed slots, `parse_error`, request status/error, source gold labels,
token usage, reasoning diagnostics, and latency. Files are replaced atomically.
The teacher's JSON parser and scoring live in `api_esconv_eval.py`; do not pass
these records to the response-generation XML scorer in `evaluation.py`.

Use the same `--input` and `--limit` for a pilot run and export. Metrics cover the
selected input scope, including missing, failed, and invalid samples as empty
predictions. The JSONL contains only recorded rows; counts explicitly expose
missing rows. `complete` means all selected API requests completed, not that all
annotations were valid. Inspect `invalid_outputs` separately.

All metrics are percentages. Primary set hit rate checks membership in the
unordered gold list; it does not measure ranking accuracy. Set exact match,
micro precision/recall/F1, macro-F1, and per-strategy scores use gold sets with
one to three labels. Gold sets larger than three are separately counted and
excluded from these set metrics; primary hit rate still includes them. Macro-F1
averages all eight strategies with zero for undefined class scores. No gold
list is truncated or treated as a ranking. `Others` may cooccur with other labels.

## 配置与试跑

`.env` 只放服务商连接信息：

```dotenv
BASE_URL=https://api.example.com/v1
API_KEY=...
MODEL=...
```

`config.yaml` 控制 `rpm`、`concurrency`、`video_max_pixels`、`fps_max_frames`、`max_output_tokens` 和温度。音视频处理需要 PATH 中有 `ffmpeg` 和 `ffprobe`。试跑每个数据集取 30 条，合计最多 90 条：

```powershell
cd E:\LearnProjects\vllm-local-workspace\外部评测
.\.venv\Scripts\python.exe .\api_responses_eval.py run --limit 30
.\.venv\Scripts\python.exe .\api_responses_eval.py export `
  --output .\results\predictions.jsonl `
  --metrics .\results\evaluation.json
```

默认数据库是 `checkpoint.sqlite3`。再次执行同一条 `run` 命令会跳过成功样本，重试失败和未处理样本。去掉 `--limit 30` 即可补跑全部剩余样本；`--dataset ed` 可只跑一个数据集。日志显示本次选中的总数、已完成数和错误数。

`export` 输出已落盘记录的快照，保留失败项及其错误信息，并直接调用 `evaluation.py` 生成评测 JSON。默认输出为仓库根目录的 `predictions.jsonl` 和 `evaluation.json`。未跑完时导出的是阶段性结果，最终交付前应确认运行摘要中成功数等于选中总数、错误数为零。

## 多模态与思考

WAV 音频通过 `input_audio` 发送。视频以 `ffprobe` 读取时长，再用 ffmpeg 均匀抽取 4 帧；每帧等比缩放且总像素不超过 50,176，与原 `VIDEO_MAX_PIXELS` 上限一致。帧数可在 YAML 中设置。输入图像由 Responses API 以 `input_image` 接收。此前配置模型的 OpenRouter endpoint 返回 `No endpoints found that support input audio`，完整 AvaMERG 评测需要支持音频的 endpoint。

`--no-audio` 和 `--text-only` 用于能力诊断，使用单独的数据库，例如 `run --smoke --no-audio --db diagnostic.sqlite3`，避免诊断结果被正式评测复用。

请求固定携带 `reasoning: {"effort":"none"}`。返回中的 reasoning token 数和 reasoning item 会写入 SQLite/预测导出；`thinking_disabled_confirmed` 只有在 reasoning token 为零且没有 reasoning item 时才为 true。若服务商忽略该参数或仍返回 reasoning，该标记为 false。

## SQLite

只有一张 `responses` 表：

```sql
CREATE TABLE responses (
    dataset TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    status TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (dataset, sample_id)
);
```

启动时一次性读取 `status='success'` 的样本标识，过滤后仅处理剩余样本。每条结束立即 UPSERT 并提交，保留 WAL；没有 run、哈希、pending/running 状态或配置版本管理。一个数据库对应固定模型、参数、prompt 和输入数据，变更这些内容时使用新的 `--db` 路径。

`result_json` 就是最终 JSONL 的一条记录，包含 `id`、`dataset`、完整 `prediction` 正文、`status`、`error`、输入/缓存输入/输出/总/reasoning token、思考关闭确认和耗时。不保存请求内容、完整 API 响应或重复的 `eval_*` 字段。token 取自服务商响应，不计算费用；API key 不写入数据库。

请求成功落盘即跳过，标签缺失或格式错误由评分处理，不因此重新生成。网络请求重试耗尽、媒体读取或抽帧失败会保存为 `error`，下次重跑。并发完成顺序不影响续传；中断时已提交的记录保留，尚未提交的请求可能重做。

Codespace 停止后可继续使用持久化的数据库；重建或删除环境前，先结束程序再备份数据库文件。旧两表数据库会被拒绝打开，请保留旧文件并使用新的路径；已有 JSONL 可以直接交给 `evaluation.py` 重算评分。

## 独立评分

`evaluation.py` 是唯一的解析和评分实现。它从预测正文提取 `<response>`、`<emotion>` 和 `<primary_strategy>`，语言指标只比较生成回复与数据集的 `reference_response`。`export` 与独立评分调用同一组函数，评测 JSON 的字段和计算口径一致。JSONL 和评测 JSON 都先写临时文件再替换。

```powershell
python .\evaluation.py `
  --predictions .\results\gpt6.1terra\predictions.jsonl `
  --output .\results\gpt6.1terra\evaluation.json `
  --markdown .\results\gpt6.1terra\evaluation.md
```

输出表格的数值均为百分比。BLEU-1 至 BLEU-4 使用 corpus brevity penalty，ROUGE-L 使用逐样本 LCS F1 的平均值，Dist-1/2 使用生成 response 的 corpus-level distinctness。`esconv` 的生成和情绪评分使用原生 8 类：`anxiety`、`depression`、`sadness`、`anger`、`fear`、`shame`、`disgust`、`nervousness`，不映射到 ED 标签。其他数据集继续使用原有 32 类词表。`overall` 按每条样本所属数据集的词表评分；越界预测词会列在 JSON 的 `diagnostics.invalid_emotion_labels` 中。

空预测仍计入样本数、格式及分类指标的分母；语言指标仅使用可提取回复且存在 reference 的样本，数量见 `response_metric_samples`。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

续传、失败重跑、并发中断和导出一致性测试使用模拟 API，不产生请求费用。视频测试在缺少本地视频或 ffmpeg 时跳过。
