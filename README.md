# Pairwise Narrative Alignment Evaluator

该项目提供了一套基于大语言模型的成对文本对齐评估流水线。输入由“锚点”文本和两个候选文本组成，模型需要输出在多个维度上的打分并给出总体更接近锚点的候选项。仓库包含：

- 构造提示词并调用兼容 OpenAI 接口的客户端（默认指向 ModelScope）；
- 解析模型输出为结构化分数与预测结果；
- 评估预测准确率的辅助脚本；
- 示例少样本数据、输入样本与输出记录。

## 目录结构

- `main.py`：主入口，循环读取输入样本，请求模型并写入预测结果。
- `llm_clients.py`：对 `openai` SDK 的轻量包装，负责重试与流式输出。
- `evaluate.py`：对照标签数据计算预测准确率。
- `prompt_template.txt`：评估提示词模板。
- `fewshot.sample.jsonl`：少样本演示数据，可选。
- `inputs.jsonl`：大批量输入示例（每行一个 JSON）。
- `config.json`：模型调用配置，包含 API 基础参数。
- `data/sample_track_a.jsonl`：较小的演示输入，可快速测试。

## 环境准备

1. 准备 Python 3.10 或更高版本的虚拟环境。
2. 安装依赖：

   ```bash
   pip install openai numpy
   ```

   > `main.py` 引用了 `numpy`（仅用于类型提示），核心依赖是 `openai` SDK 兼容接口。

3. 配置 `config.json`：
   - `api_key`：模型服务的访问密钥。
  - `base_url`：OpenAI 兼容接口的基础地址（默认示例为 ModelScope 推理服务）。
   - 其余字段（`temperature`、`max_tokens`、`top_p`、`timeout_s`、`max_retries`、`system_prompt`）可根据需要调整。


## 数据格式

输入文件为 JSON Lines 格式，每行结构如下：

```json
{
  "anchor_text": "基准文本",
  "text_a": "候选 A",
  "text_b": "候选 B",
  "text_a_is_closer": true
}
```

- `text_a_is_closer` 为标签，用于离线评估，可在预测阶段忽略。
- `fewshot.sample.jsonl` 使用同样的字段，额外包含 `target`（正确答案）与 `why`（参考理由），供提示模板插入少样本示例。

模型输出被解析为下列结构并逐行写入 `outputs.jsonl`：

```json
{
  "scores_a": {
    "abstract_theme": 8.0,
    "action_plan": 7.0,
    "outcomes": 6.0
  },
  "scores_b": {
    "abstract_theme": 5.0,
    "action_plan": 4.0,
    "outcomes": 5.0
  },
  "score_a": 7.0,
  "score_b": 4.7,
  "answer": "A",
  "pred_is_a": true,
  "why": "模型返回的文字解释"
}
```

对于解析失败或请求异常的样本，会记录：

```json
{"error": "...", "record_index": 12}
```

## 运行预测

```bash
python main.py \
  --input inputs.jsonl \
  --output outputs.jsonl \
  --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --stream
```

参数说明：

- `--input`：输入 JSONL 路径，默认 `inputs.jsonl`。可切换为 `data/sample_track_a.jsonl` 进行快速验证。
- `--output`：输出 JSONL 路径（默认 `outputs.jsonl`）。
- `--model`：模型名称或部署 ID。
- `--stream`：可选标志，启用后使用流式 API，适合需要实时查看输出的情境。

程序会逐条样本调用模型、解析结果、写入文件，并在请求之间暂停 1 秒以避免限流。

## 评估预测

在 `outputs.jsonl` 生成后，可运行：

```bash
python evaluate.py
```

脚本将逐行比对 `inputs.jsonl` 与 `outputs.jsonl`，统计 `pred_is_a` 与标签 `text_a_is_closer` 的一致率，并打印形如 `Correct: 123/200 (61.50%)` 的摘要。

## 自定义与扩展

- **调整提示词**：直接编辑 `prompt_template.txt`。模板使用 `str.format` 占位符（`{few_shots}`、`{anchor}`、`{text_a}`、`{text_b}`），编辑时注意保留花括号并对 `{` 进行转义（双写）。
- **少样本示例**：将额外示例写入 `fewshot.sample.jsonl`，模型会在提示中看到这些完整案例。缺少该文件时脚本会回退为零示例。
- **其他模型/服务**：如需连接不同的 OpenAI 兼容服务，修改 `config.json` 中的 `base_url` 和 `api_key` 即可；若底层 SDK 不兼容，请在 `llm_clients.py` 中实现新的客户端。
- **错误追踪**：`main.py` 捕获周期内的异常并写入输出文件，可据此定位问题样本。

## 常见问题

- **提示返回非 JSON**：脚本会尝试截取 Markdown 代码块或花括号包裹的片段进行解析。若经常失败，建议在模板中强调输出格式或加入更多高质量少样本。
- **请求超时或 429**：调整 `config.json` 中的 `timeout_s`、`max_retries`，或在主循环增加更长的 `time.sleep` 间隔。
- **依赖冲突**：项目仅依赖 `openai` 和 `numpy`，如与现有环境冲突，建议使用独立虚拟环境。

欢迎在此基础上扩展评估维度、记录更多元的指标，或接入不同的模型服务。
