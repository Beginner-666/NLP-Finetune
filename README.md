# Qwen2.5-0.5B 工具调用微调

项目包含训练和评测代码、阶段三数据构造、LoRA 权重及实验记录。详细实验口径、结果与分析见[实验交接文档](实验交接.md)。

## 目录结构

- `config.yaml`：准备阶段约定的模型、课程数据和输出目录等路径
- `src/`：数据构造、训练、验证和评测的 Python 代码
- `scripts/run_stage3.sh`：阶段三数据检查/生成及 B～F 训练、评测入口
- `raw_data/`：课程数据解压目录（由 `作业二_学生发放包-1.zip` 解压）
- `stage3_data/`：阶段三构造数据（脚本生成，已被 `.gitignore` 忽略）
- `results/`：训练与评测产物（脚本生成，已被 `.gitignore` 忽略）

以下命令均在仓库根目录运行。

## 复现前准备

1. **Python 与环境**

   先安装带 CUDA 支持的 PyTorch，再按 `requirements.txt` 安装其余依赖（例如使用 conda 环境 `nlp-sft`）：

   ```bash
   conda activate nlp-sft
   python3 -m pip install -r requirements.txt
   ```

   `scripts/run_stage3.sh` 默认调用当前 `PATH` 中的 `python3`；如需指定解释器，可设置 `PYTHON`：

   ```bash
   export PYTHON=/path/to/conda/envs/nlp-sft/bin/python
   ```

   脚本会设置 `PYTHONPATH="$PWD/.stage2-deps:$PWD/.stage1-deps"` 以兼容原有服务器依赖目录；在 conda 环境中这两个目录不存在也无影响。

2. **路径配置（`config.yaml`）**

   按本机环境编辑仓库根目录的 [config.yaml](config.yaml)，所有路径支持相对仓库根目录或绝对路径：

   ```yaml
   paths:
     model: /path/to/Qwen2.5-0.5B        # Base 权重目录
     course_zip: 作业二_学生发放包-1.zip
     course_data: raw_data
     stage3_data: stage3_data
     results: results
     recheck_f_run: results/stage3-F-20261218-223641
   ```

   课程数据和模型也可放在 `data/`、`model/` 等目录下（已在 `.gitignore` 中忽略），并把对应路径写入 `config.yaml`。

3. **课程数据**

   将课程发放包放到 `config.yaml` 的 `course_zip` 指定位置并解压到 `course_data`。使用默认路径时：

   ```bash
   unzip -n 作业二_学生发放包-1.zip -d raw_data
   ```

   `scripts/run_stage3.sh` 在 `course_data` 不存在时会按配置自动解压。

4. **GPU 设置**

   训练脚本要求仅暴露一块 GPU：

   ```bash
   export CUDA_VISIBLE_DEVICES=0
   ```

## 阶段一：Base 评测

使用课程诊断集评测原始基座，默认输出到 `config.yaml` 中 `paths.results` 指定的目录（默认 `results/stage1-<时间戳>/`）：

```bash
python3 src/stage1_eval.py
```

如需覆盖模型或输出路径，可附加 `--model`、`--output`。当前 `src/stage1_eval.py` 默认读取课程诊断集 `dev_questions.jsonl` 和 `dev_answers.jsonl`（500 题）；最终 `test_*` 集的显式切换尚待实现（见交接文档待办）。加 `--limit 2` 可做快速检查，用 `--quick100` 可只跑前 100 道诊断题。

## 阶段二：A 组训练与评测

A 组默认读取 `config.yaml` 中 `course_data` 下的 `train/initial_train.jsonl` 和 `train/validation.jsonl`，训练完成后加载导出的 adapter 评测诊断集：

```bash
run_dir="results/stage2-$(date +%Y%m%d-%H%M%S)"
python3 src/stage2_train.py --output "$run_dir"
python3 src/stage1_eval.py \
  --adapter "$run_dir/adapter" \
  --output "$run_dir/dev"
```

训练目录会保存 `adapter/`、checkpoint、`encoding_check.json`、`run_config.json`、`trainer_history.json` 和 `train_summary.json`。如修改了 `paths.results`，请相应调整命令中的 `run_dir`。

## 阶段三：B～F 数据构造、训练与评测

### 1. 构造阶段三数据（可单独执行）

数据生成脚本均从 `config.yaml` 中 `course_data` 对应的解压目录读取课程训练数据，固定随机种子 42，输出到 `paths.stage3_data`（默认 `stage3_data/`）：

```bash
python3 src/stage3_data.py   # 生成 B/C/D 及 stats.json
python3 src/stage3_e.py      # 生成 E，需已有 D.jsonl
python3 src/stage3_f.py      # 生成 F、F_validation、来源与 F_stats.json，需已有 D.jsonl
```

注意：

- `stage3_data.py` 在 `stage3_data/` 已存在时会报错；需要重建时先移走/删除旧目录。
- `stage3_e.py` 和 `stage3_f.py` 会覆盖对应输出文件。

### 2. 训练并评测 B～F

使用统一入口按版本依次训练和评测，支持 `B C D E F`，不传参数时默认 `B C D`：

```bash
# 训练并评测单个或多个版本
bash scripts/run_stage3.sh D
bash scripts/run_stage3.sh B C D E F
```

脚本行为：

- 按 `config.yaml` 中的 `course_data`、`course_zip` 检查课程数据，缺失时自动解压；
- 按 `paths.stage3_data` 检查数据，缺失时先生成 B/C/D，E 或 F 数据缺失时按需生成；
- 每个版本输出到 `paths.results` 下的 `stage3-<版本>-<时间戳>/`，训练后自动评测并写入 `dev/`；
- F 版本自动使用 `stage3_data/F_validation.jsonl` 和 `--generation-validation` 选点。

### 3. 可选：F 组课程原始验证集补测

`src/recheck_f.py` 用于交接文档第 7 节记录的留存 F 权重补测，从 `config.yaml` 读取 `paths.model` 与 `paths.recheck_f_run`（默认 `results/stage3-F-20261218-223641`），并固定检查点步数；如用于新的 F 训练结果，需要更新 `recheck_f_run` 并调整检查点步数。

### 4. 可选：C/D 自建验证集消融

`scripts/run_ablation.sh` 从零重训 C、D，统一使用 `stage3_data/F_validation.jsonl`（500 条）和 `--generation-validation` 按生成调用准确率选点，并保留全部 3 个 epoch 的检查点，输出到 `paths.results` 下的 `ablation-<版本>-selfval-<时间戳>/`，训练后自动评测并写入 `dev/`：

```bash
bash scripts/run_ablation.sh C D
```

### 5. 可选：工具 scheme 零样本消融

`scripts/run_scheme_ablation.sh` 不训练，直接用 Base 模型评测 B 组工具 scheme（`type/properties/required` 结构）。默认只跑 `b`，输出到 `paths.results` 下的 `ablation-scheme-b-<时间戳>/`；也可额外传 `original`（诊断集原始格式）或 `a`（A 组扁平参数结构）做对照，或直接给 `src/stage1_eval.py` 传 `--tool-scheme {original,a,b}`：

```bash
bash scripts/run_scheme_ablation.sh b original a
```

## 当前 F 组结果

F 组使用课程原始验证集重训后，按验证损失选中第 3 轮，在 500 道诊断题上答对 353 题（70.6%）。[评测结果](results/stage3-F-course-20261219-091556-856976-resume/dev/summary.json) · [LoRA 权重](results/stage3-F-course-20261219-091556-856976-resume/adapter/)
