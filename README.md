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
     stage3_data: stage3_data/v2
     results: results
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

默认评测 `--split dev`。可用 `--quick100` 读取课程指定的 100 个诊断 ID，或用 `--limit 2` 做小样本检查。方案锁定后，三个阶段分别使用 `--split test`，保持相同的原始工具定义、提示拼接、生成预算和判分规则。最终测试集不参与选择模型。

默认保留自然生成，最多 256 个新 token。CUDA 上优先使用 BF16，不支持时回退 FP16。逐题输出保留原文、结束原因、具体停止 token 和数组后的非空白文本标记。汇总中的 `clean_array_eos` 表示完整调用数组后无多余文本且自然停止的题数，分母为全部题目。可选 `--stop-at-array` 仅在首个完整调用数组解析成功后停止，该模式不报告自然停止率。对照实验应统一停止方式。

## 阶段二：A 组训练与评测

A 组默认读取 `config.yaml` 中 `course_data` 下的 `train/initial_train.jsonl` 和 `train/validation.jsonl`，训练完成后加载导出的 adapter 评测诊断集：

```bash
run_dir="results/stage2-$(date +%Y%m%d-%H%M%S)"
python3 src/stage2_train.py --output "$run_dir"
python3 src/stage1_eval.py \
  --adapter "$run_dir/adapter" \
  --output "$run_dir/dev"
```

提示中的 ChatML 分隔符保持不变。仅答案和模型配置指定的原生 EOS 参与监督。先用 `python3 src/stage2_train.py --inspect-only` 核对训练和验证样本的格式、监督文本和最后一个 token。更换 EOS 或工具格式后请从基座重训。

训练目录会保存 `adapter/`、checkpoint、`encoding_check.json`、`run_config.json`、`trainer_history.json` 和 `train_summary.json`。如修改了 `paths.results`，请相应调整命令中的 `run_dir`。

## 阶段三：B～F 数据构造、训练与评测

### 1. 构造阶段三数据（可单独执行）

数据生成脚本均从 `config.yaml` 中 `course_data` 对应的解压目录读取课程训练数据，固定随机种子 42，输出到 `paths.stage3_data`（默认 `stage3_data/v2/`）：

```bash
python3 src/stage3_data.py   # 生成 B/C/D 及 stats.json
python3 src/stage3_e.py      # 生成 E，需已有 D.jsonl
python3 src/stage3_f.py      # 生成 F、F_validation、来源与 F_stats.json，需已有 D.jsonl
```

注意：

- 使用独立的 `paths.stage3_data` 目录保留旧数据。生成 B/C/D 时目标目录必须尚不存在。不要将旧版 D 与新版 F 混用。
- 扁平参数按类型与描述中的可选标记、明确的默认值说明推断必填项。孤立的 default 字段可能是示例值，不能据此判定可选。仅保留类型匹配的可选参数默认值。此处仍是启发式判断。
- B/C 保留原始训练对照的请求和标签，未通过严格校验的原始行号写入 `stats.json` 的 `initial_conflict_lines`。D/F 使用严格校验。F 的负样本保留原请求并移除适用工具，取消占位符替换。E 保留为模板合成对照。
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
- B～F 主实验均使用课程验证集并按最低验证损失选点。训练工具为嵌套格式时，验证工具在内存中应用相同转换，保持请求、顺序和答案不变。A 和 B2 保持扁平格式。

### 3. 留存检查点补测

向 `python3 src/recheck_f.py 训练目录` 传入包含检查点、训练配置和编码记录的运行目录。默认使用课程原始扁平验证集，嵌套版本加 `--schema nested`。脚本从编码记录恢复目标结束符，只比较指定目录内的留存检查点。每次输出独立结果，不写交接文档。

### 4. 自建验证集消融

`bash scripts/run_ablation.sh C D F` 单独使用 F_validation 的 500 条样本，按生成调用准确率选点。这个对照同时改变了验证数据与选点指标，不能单独归因于其中一项。比较 C 与 D、D 与 F 时也应说明样本来源、规模和配比的变化。

### 5. 可选：工具 scheme 零样本消融

`scripts/run_scheme_ablation.sh` 不训练，直接用 Base 模型评测 B 组工具 scheme（`type/properties/required` 结构）。默认只跑 `b`，输出到 `paths.results` 下的 `ablation-scheme-b-<时间戳>/`；也可额外传 `original`（诊断集原始格式）或 `a`（A 组扁平参数结构）做对照，或直接给 `src/stage1_eval.py` 传 `--tool-scheme {original,a,b}`：

```bash
bash scripts/run_scheme_ablation.sh b original a
```

## 运行回归检查

在项目根目录执行 `PYTHONPATH=src python3 -m unittest scripts.test_pipeline`。这些检查使用构造样本，不访问模型或课程测试集。

## 历史 F 组结果（修复前）

旧版 F 的分数按数组前缀判定，498 个可解析输出均带有多余文本。该结果不能代表修复后的自然停止能力。旧版使用课程原始验证集重训后，按验证损失选中第 3 轮，在 500 道诊断题上答对 353 题（70.6%）。

本轮重训与诊断结果见[实验交接](实验交接.md)。权重、检查点及逐题输出仅保存在本地。
