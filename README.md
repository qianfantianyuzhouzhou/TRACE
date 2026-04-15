# TRACE: Efficient Test-Time Scaling via Temporal Reasoning Aggregation

## 📄 Paper
- ACL 2026 Findings
- [Paper PDF] : Comming soon
- [ArXiv] : Comming soon
- [Project Page] : Comming soon

---

## ⚡ TL;DR
We propose TRACE, a training-free early-exit method that significantly reduces reasoning tokens (by 25–30%)  while preserving accuracy (within 1–2%) across multiple benchmarks.

Instead of relying on single-step confidence, TRACE aggregates temporal signals across reasoning steps  to detect convergence, enabling efficient and reliable test-time scaling for large language models.

---

## 🚀 Quick Start
### 1. Environment Setup

We recommend using Python 3.10+ and installing dependencies in a clean virtual environment.

```bash
conda create -n trace python=3.10
conda activate trace
pip install --upgrade pip
pip install -r requirements.txt
```

- We use `vllm==0.8.4` in our experiments.
- `flash-attn` is not required in our setup.
- Some packages (e.g., `vllm`, `deepspeed`, `bitsandbytes`) require a properly configured CUDA environment.

### 2. Run API_SERVER

```bash
CUDA_VISIBLE_DEVICES=0,1 \
vllm serve Qwen3-8b \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --dtype float16
  
CUDA_VISIBLE_DEVICES=2,3 \
vllm serve Qwen3-8b \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 \
  --port 8001 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --dtype float16
```

### 3. Run TRACE (early stop)

```bash
python generate_parallel.py \
  --num_of_models 2 \
  --max_generate_workers 16 \
  --model_name_or_path Qwen3-8b \
  --data_name math \
  --verify_model_name_or_path Qwen3-8b \
  --need_llm_judge
```

### 4. Run analysis

```bash
python analysis.py \
  --model_name_or_path Qwen3-8b \
  --data_name math
```



## 📂 Dataset
### Supported Benchmarks
- OlympiadBench
- MATH500
- AIME24/25
- AMC23
- GPQA-D

### Data Format

---

## 📈 Output & Evaluation
### Output Format
- json / jsonl 结构

## 📈 Output Format

The analysis script outputs a JSONL file (`early_stop_diff_strategy_detailed.jsonl`), where each line corresponds to the performance of one early stopping strategy.

### Example

```json
{
  "early_stop_method": "method_name",
  "early_stops_count": 123,
  "early_stop_acc": 0.8421,
  "early_stop_steps_count": 4567,
  "early_stop_steps_avg_token_count": 132.45,
  "no_stop_acc": 0.8532,
  "no_stop_steps_cont": 7890,
  "no_stop_avg_token_count": 210.67
}
```

### Field Description

- **early_stop_method**
   The name of the early stopping strategy.

------

### Early-Stop Metrics

- **early_stops_count**
   The number of instances where early stopping is triggered.
- **early_stop_acc**
   The overall accuracy when early stopping is applied.
- **early_stop_steps_count**
   The total number of reasoning steps used under early stopping.
- **early_stop_steps_avg_token_count**
   The average number of tokens consumed per instance under early stopping.

------

### Full-Reasoning (No Stop) Metrics

- **no_stop_acc**
   The accuracy when using full-length reasoning without early stopping.
- **no_stop_steps_cont**
   The total number of reasoning steps without early stopping.
- **no_stop_avg_token_count**
   The average number of tokens consumed per instance without early stopping.

---

## 📊 Evaluation Protocol

### Known Issues in Benchmark Evaluation

We observe that the official evaluation script of **OlympiadBench** may occasionally produce incorrect judgments, 
where correct answers are marked as incorrect due to strict or brittle matching rules (e.g., formatting variations).

This issue has also been noted in prior works, especially for open-form mathematical reasoning tasks.

---

### Our Solution: LLM-based Judgment

To mitigate this issue, we incorporate an additional **LLM-based evaluation step (`llm_judge`)**:

- We use a strong language model to verify whether the predicted answer matches the ground truth.
- The model is prompted to perform semantic equivalence checking rather than exact string matching.
- This helps handle variations such as formatting, equivalent expressions, and minor differences in representation.

---

### Final Decision Rule

For each prediction, we consider it **correct if either**:

- Exact match evaluation returns `True`, or
- LLM-based judgment (`llm_judge`) determines the answer is correct.

---

### Fair Comparison

To ensure fairness and consistency:

- All methods (including baselines) are evaluated under the **same evaluation protocol**.
- Reported results in this repository are **recomputed using our evaluation pipeline**.

---

### Notes

- The LLM judge is only used for evaluation and does not affect model generation.
- This evaluation protocol is particularly important for long-form reasoning benchmarks.



## 📖 Citation

Coming soon
