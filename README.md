# 外部 API 评测

`api_responses_eval.py` 读取 `test_dataset/*.jsonl`，固定 `detailed` prompt 做 zero-shot，负责生成、断点续传和导出。`api_backend.py` 为两个评测脚本提供 Responses、Chat Completions 和 Gemini 原生接口；`evaluation.py` 负责生成结果的标签解析和评分。

## ESConv teacher strategy evaluation

`api_esconv_eval.py` labels the existing `reference_response`, with one required
`primary_strategy` and optional `secondary_strategy` / `tertiary_strategy`.
Unused slots are JSON `null`; non-null labels must be distinct and consecutive.
The English prompt is embedded in `DEFAULT_PROMPT`; `--prompt` accepts replacement
text containing the same token-budget placeholders. The source emotion label remains known
input, is preserved under `gold.emotion`, and is neither generated nor scored.
Gold strategies never enter the API request. This evaluator is text-only.

It uses the same `.env` API type and connection settings, and
`config.yaml` rate, concurrency, sampling, and output-token options as the response
evaluator. CLI options override YAML. `--strategy-max-tokens` defaults to 24 and
is a prompt instruction; only the total output budget is enforced by the API.
No local tokenizer or model is loaded. Thinking settings depend on the API and model; see below.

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
One database corresponds to fixed input, API type, provider, model, parameters, and prompt; use a new
`--db` when changing these. The response evaluator's database is incompatible.

`export` writes only successful results in input order to
`results/esconv_teacher/predictions.jsonl`, and scores to
`results/esconv_teacher/evaluation.json`. Each JSONL row includes raw `prediction`,
the three parsed slots, `parse_error`, source gold labels, token usage, reasoning
diagnostics, and latency. Request errors remain in the checkpoint and are reported
in the metrics, but are omitted from predictions and prediction-metric denominators.
Files are replaced atomically.
The teacher's JSON parser and scoring live in `api_esconv_eval.py`; do not pass
these records to the response-generation XML scorer in `evaluation.py`.

Use the same `--input` and `--limit` for a pilot run and export. Prediction-quality
metrics use only successful API predictions; request errors and samples without a
record are excluded. Successful but invalid outputs remain in quality metrics as
empty predictions. `completion_rate` is successful API predictions divided by all
selected samples, and `complete` indicates whether every selected sample completed
successfully.
The JSONL contains successful recorded rows, including invalid model outputs;
inspect `invalid_outputs` separately.

All metrics are percentages. Primary set hit rate checks membership in the
unordered gold list; it does not measure ranking accuracy. Set exact match,
micro precision/recall/F1, macro-F1, and per-strategy scores use gold sets with
one to three labels. Gold sets larger than three are separately counted and
excluded from these set metrics; primary hit rate still includes them. Macro-F1
averages all eight strategies with zero for undefined class scores. No gold
list is truncated or treated as a ranking. `Others` may cooccur with other labels.

For secondary / tertiary slots, `*_count_gap` is the number of scored gold sets
with exactly 2 / 3 labels minus the number of valid non-null slot predictions;
`*_count_gap_rate` divides this signed difference by `scored_samples` × 100%.
`*_hit_rate` is gold-set membership hits divided by non-null slot predictions
× 100% (null when none are emitted). These rates also appear in the export console.

## 配置与试跑

`.env` 配置接口类型和服务商连接信息，接口都必须填写 `BASE_URL`、`API_KEY`、`MODEL`：

```dotenv
API_TYPE=responses
BASE_URL=https://api.example.com/v1
API_KEY=...
MODEL=...
```

| `API_TYPE` | 接口 | `BASE_URL` 示例 | 实际请求路径 |
|---|---|---|---|
| `responses`（默认） | OpenAI Responses | `https://provider.example/v1` | `/v1/responses` |
| `completions` | OpenAI Chat Completions | `https://provider.example/v1` | `/v1/chat/completions` |
| `gemini` | Gemini 原生 `generateContent` | `https://provider.example/v1beta` | `/v1beta/models/{MODEL}:generateContent` |
| `jev` | Decisions（使用 `api_esconv_jev.py`） | `https://openrouter.ai/api/alpha` | `/api/alpha/decisions` |

`response` 也作为 `responses` 的别名接受。脚本支持 `--api-type` 覆盖 `.env`。`completions` 指聊天接口；`gemini` 使用 `google-genai`，适用于第三方 Gemini 原生协议，不走 Google 默认地址。

JEV 使用独立脚本，单个 `strategy` choice 问题。在 `config.yaml` 中用 `prompt_mode: ORIGIN`（默认）选择论文原版八类定义，指令仅为“选择 reference_response 使用的主要支持策略”；`prompt_mode: DETAILED` 保留 `vllm-jev.ipynb` 的原有指令、示例和边界规则。两种模式均使用英文请求，`state` 为含一段 JSON 文本的列表；保留 emotion gold 作为上下文，不发送 strategy gold。不发送 temperature、top_p、token budget 或 reasoning 参数。切换模式需换 `--db`；旧版无模式字段的检查点按 `DETAILED` 识别，导出按记录中的模式校验，不依赖当前 YAML 设置。

```powershell
.\.venv\Scripts\python.exe .\api_esconv_jev.py run --api-type jev `
  --base-url https://openrouter.ai/api/alpha --model liquid/d1.3-ultra --limit 30
.\.venv\Scripts\python.exe .\api_esconv_jev.py export --limit 30
```

密钥使用 `.env` 的 `API_KEY`，也支持 `OPENROUTER_API_KEY`。可将 `.env` 的 `API_TYPE`、`BASE_URL`、`MODEL` 配成上述值后省略对应参数；`BASE_URL` 也可填写完整 `/decisions` 地址。默认独立数据库 `esconv_jev_checkpoint.sqlite3`，输出 `esconv_jev_predictions.jsonl` 和 `esconv_jev_evaluation.json`。保留完整 `answers`（包括服务端返回的 confidence 等字段）、八类概率和 usage；验证概率完整、归一化且选择最大项。失败可续跑，输入、payload、模型或地址变化须换 `--db`。指标只统计有效成功样本的主策略 gold 集合命中率，不统计次策略和第三策略。

`BASE_URL` 填服务商的 API 基地址，不包含 `/responses`、`/chat/completions` 或具体模型方法。保留第三方要求的代理路径前缀；不再强制以 `/v1` 结尾。Gemini 地址末尾的 `/v1`、`/v1beta`、`/v1alpha` 会作为 API 版本使用，不会重复添加；未写版本时默认追加 `/v1beta`。例如 `https://provider.example/proxy/v1beta` 会请求 `/proxy/v1beta/models/{MODEL}:generateContent`。

安装依赖：

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

切换接口、服务商或模型时使用新的 `--db` 路径。现有数据库按样本 ID 续传，不会自动区分新旧配置。新记录包含 `api_type`、`model`、`response_status` 和 `finish_reason`，便于检查请求使用的协议及结束原因。

`config.yaml` 控制 `rpm`、`concurrency`、`video_max_pixels`、`fps_max_frames`、`max_output_tokens` 和温度。音视频处理需要 PATH 中有 `ffmpeg` 和 `ffprobe`。试跑每个数据集取 30 条，合计最多 90 条：

```powershell
cd E:\LearnProjects\vllm-local-workspace\外部评测
.\.venv\Scripts\python.exe .\api_responses_eval.py run --limit 30
.\.venv\Scripts\python.exe .\api_responses_eval.py export `
  --output .\results\predictions.jsonl `
  --metrics .\results\evaluation.json
```

默认数据库是 `checkpoint.sqlite3`。再次执行同一条 `run` 命令会跳过成功样本，重试失败和未处理样本。去掉 `--limit 30` 即可补跑全部剩余样本；`--dataset ed` 可只跑一个数据集。日志显示本次选中的总数、已完成数和错误数。

`export` 只导出成功返回的记录，并只以这些记录计算评测指标；失败项不会写入预测文件或计入分母，导出摘要会报告排除的失败数。默认输出为仓库根目录的 `predictions.jsonl` 和 `evaluation.json`。未跑完时导出的是阶段性结果，最终交付前应确认运行摘要中成功数等于选中总数、错误数为零。

## 多模态与思考

WAV/MP3 音频在 OpenAI 两种接口中使用 `input_audio`，在 Gemini 中转换为带 MIME 类型的 `inline_data`。视频以 `ffprobe` 读取时长，再用 ffmpeg 均匀抽取 4 帧；每帧等比缩放且总像素不超过 50,176。帧数可在 YAML 中设置。抽取的图片分别转换成 Responses 的 `input_image`、Chat Completions 的 `image_url` 或 Gemini 的 `inline_data`。服务商和所选模型仍需支持对应输入模态。

`--no-audio` 和 `--text-only` 用于能力诊断，使用单独的数据库，例如 `run --smoke --no-audio --db diagnostic.sqlite3`，避免诊断结果被正式评测复用。

Responses 请求携带 `reasoning: {"effort":"none"}`；Chat Completions 使用 `reasoning_effort="none"`，输出上限使用 `max_completion_tokens`。Gemini 2.5 Flash 系列请求 `thinking_budget=0`；Gemini 3 Flash 使用 `MINIMAL`，Gemini 3 Pro 使用 `LOW`，这些 Gemini 3 模型不能完全关闭思考。其他模型和无法识别的第三方模型别名保留服务端思考默认值。参数不被服务商支持时会记录请求错误，不会自动删参数重试。

统一提取 reasoning token 及暴露的思考信息，思考正文不进入 `prediction`。`thinking_disabled_confirmed` 只有在 reasoning token 明确为零且没有思考项或思考正文时才为 true；缺少统计保留为未知，标记为 false。Gemini 的 `output_tokens` 为候选文本 token 加服务端报告的思考 token，后者也单列为 `reasoning_tokens`。

Chat Completions 的 `length`、`content_filter`，以及 Gemini 的 `MAX_TOKENS`、安全拦截等状态统一记录为 `response_status="incomplete"`，保留 `finish_reason`。这类返回和原 Responses 截断一样落盘，不自动重跑；ESConv 会将其标为无效标注。SDK 内置重试关闭，仍由原脚本控制重试次数和限速。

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

启动时一次性读取 `status='success'` 的样本标识，过滤后仅处理剩余样本。每条结束立即 UPSERT 并提交，保留 WAL；没有 run、哈希、pending/running 状态或配置版本管理。一个数据库对应固定接口、服务商、模型、参数、prompt 和输入数据，变更这些内容时使用新的 `--db` 路径。

`result_json` 就是最终 JSONL 的一条记录，包含 `id`、`dataset`、完整 `prediction` 正文、`status`、`error`、输入/缓存输入/输出/总/reasoning token、思考关闭确认和耗时。不保存请求内容、完整 API 响应或重复的 `eval_*` 字段。token 取自服务商响应，不计算费用；API key 不写入数据库。

请求成功落盘即跳过，标签缺失或格式错误由评分处理，不因此重新生成。网络请求重试耗尽、媒体读取或抽帧失败会保存为 `error`，下次重跑。并发完成顺序不影响续传；中断时已提交的记录保留，尚未提交的请求可能重做。

Codespace 停止后可继续使用持久化的数据库；重建或删除环境前，先结束程序再备份数据库文件。旧两表数据库会被拒绝打开，请保留旧文件并使用新的路径；已有 JSONL 可以直接交给 `evaluation.py` 重算评分。

## 独立评分

生成任务的解析和评分统一由 `evaluation.py` 实现。它从预测正文提取 `<response>`、`<emotion>` 和 `<primary_strategy>`，语言指标只比较生成回复与数据集的 `reference_response`。`export` 与独立评分调用同一组函数，评测 JSON 的字段和计算口径一致。JSONL 和评测 JSON 都先写临时文件再替换。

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

续传、失败重跑、并发中断和导出一致性测试使用模拟 API。`test_api_backend.py` 用真实 SDK 连接本机模拟 HTTP 服务，验证三种协议的路径、认证、多模态请求、结束状态、token 和思考解析，并验证两个评测脚本都能切换接口。这些测试不调用外部模型，不产生请求费用。视频测试在缺少本地视频或 ffmpeg 时跳过。

协议依据：[OpenAI Responses](https://developers.openai.com/api/reference/resources/responses/methods/create)、[Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)、[Google Gen AI Python SDK](https://github.com/googleapis/python-genai)、[Gemini generateContent](https://ai.google.dev/api/generate-content)。
