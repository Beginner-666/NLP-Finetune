# Qwen2.5-0.5B 工具调用微调

项目包含训练和评测脚本、阶段三数据、LoRA 权重及实验记录。详见[实验交接文档](实验交接.md)。

Python 数据构造、训练和评测代码位于 `src/`，运行脚本位于 `scripts/`（阶段三入口为 `scripts/run_stage3.sh`）。以下命令均在仓库根目录运行；生成的阶段三数据写入 `stage3_data/`，训练和评测结果写入 `results/`。

在仓库根目录解压课程数据，脚本将从解压目录读取训练集和评测集。

```bash
unzip -n 作业二_学生发放包-1.zip -d 作业二_学生发放包-1
```

本地依赖目录未纳入版本控制。请在安装了 PyTorch 的环境中按两个 requirements 文件配置依赖，并按交接文档指定本机 Qwen2.5-0.5B Base 的路径。

F 组使用课程原始验证集重训后，按验证损失选中第 3 轮，在 500 道诊断题上答对 353 题（70.6%）。[评测结果](results/stage3-F-course-20261219-091556-856976-resume/dev/summary.json) · [LoRA 权重](results/stage3-F-course-20261219-091556-856976-resume/adapter/)
