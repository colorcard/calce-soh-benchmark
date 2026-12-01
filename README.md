# CALCE 电池健康状态估计基准

这个项目比较传统回归、轻量多层感知机（MLP）和经 LoRA／QLoRA 微调的 Qwen3-1.7B，从同一循环的充电观测估计容量型电池健康状态（SOH）。核心问题是：当输入只有少量结构化数值时，微调大语言模型能否改善留出电池上的预测？

## 实验概况

- **数据**：CALCE CS2_35 至 CS2_38，筛选后保留 3,794 个循环。参考 SOH 为当次有效放电容量除以同一电池的初始参考容量，再乘以 100。模型输入只含充电阶段取得的特征。
- **特征**：`core3` 为恒流时间、恒压时间和恒流能量；`all10` 另含容量、能量、电压和阶段容量比例。MLP 与 Qwen3 接收同样精度的十进制定点值。
- **划分**：外层按整块电池留出测试，内层在其余三块之间轮换验证并按电池等权平均 MAE。选定超参数后，用三块开发电池重训。测试数据不参与模型拟合或超参数选择。
- **评价**：整体与逐电池 MAE、RMSE、MedAE、P95 和 MaxAE。误差单位为 SOH 百分点。Qwen3 另报告数值可解析率，越界预测以原值计分。

### 核心结果

| 方法 | 特征 | MAE | RMSE |
|---|---|---:|---:|
| 线性回归 | 内层选择 | 1.056 | 3.437 |
| 随机森林 | 内层选择 | 0.994 | 2.983 |
| XGBoost | 内层选择 | 0.816 | 2.105 |
| Qwen3 | 3 项 | 0.926 | 3.103 |
| Qwen3 | 10 项 | 0.870 | 3.079 |
| MLP | 3 项 | 0.800 | 2.288 |
| MLP | 10 项 | **0.624** | **1.460** |

相同十项输入下，MLP 的整体 MAE 比 Qwen3 低 28.3%。在用于计时的工作站上，MLP（CPU 单线程）和 Qwen3（RTX 5070 Ti）的单样本推理中位数分别为 0.144 ms 和 211.252 ms。两种实现采用不同硬件，耗时仅代表所测条件。

SOH 低于 40% 的 368 个循环中，Qwen3 的 RMSE 更低。单独检查其中 364 个非首循环时，MLP 的 RMSE 更低。四个工作簿首循环足以改变合并指标的排序。样本来自四块同系列电池，分层结果应结合样本量解读。

## 复现

所有命令从仓库根目录运行。CPU 实验可使用 Python 3.12 或 3.13。Qwen3 重训另需支持 BF16 与 4-bit NF4 的 NVIDIA CUDA 环境，以及与驱动兼容的 PyTorch。

### 1. 准备原始数据和冻结快照

从 CALCE 官方页面获取 `CS2_35.zip`、`CS2_36.zip`、`CS2_37.zip`、`CS2_38.zip`，放到 `data/raw/calce/`。链接见 [CALCE Battery Data](https://calce.umd.edu/battery-data)。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

awk '$2 ~ /^data\/raw\// {print}' protocol/SHA256SUMS | shasum -a 256 -c
for id in 35 36 37 38; do
  unzip -q "data/raw/calce/CS2_${id}.zip" -d data/raw/calce
done
python scripts/prepare_calce.py
python scripts/restore_calce_snapshot.py
```

预处理去重后建立稳定的循环编号，并用电流积分复核计量容量。`restore_calce_snapshot.py` 校验生成文件与正式实验的 SHA-256 后才创建冻结目录。不一致时会报出对应文件，方便核对原始归档和运行环境。

### 2. CPU 基线

```bash
python scripts/encode_calce.py
python scripts/evaluate_calce.py protocol --suite traditional --data data/frozen/calce_v1/features.csv
python scripts/evaluate_calce.py baseline --suite traditional --data data/frozen/calce_v1/features.csv
python scripts/run_calce_mlp.py
```

传统回归输出至 `data/processed/calce/traditional_baseline/`，MLP 输出至 `runs/calce_mlp_v1/`。两者均保存预测和指标。

### 3. Qwen3 训练与独立测试

先安装对应 CUDA 版本的 PyTorch，再执行：

```bash
python -m pip install -r requirements-qwen3.txt
python scripts/build_calce_sft.py
python scripts/run_calce_qwen3_study.py plan --scope all
python scripts/run_calce_qwen3_study.py run --scope comparison
```

`plan` 用于检查任务列表，`comparison` 跑一个固定的内层对照。完整实验使用以下命令：

```bash
python scripts/run_calce_qwen3_study.py run --scope all
python scripts/verify_calce_qwen3_study.py
```

正式实验比较 BF16 LoRA、4-bit QLoRA 和第 1、3、5 轮检查点，有效批大小为 16。模型版本固定为 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，默认通过 Hugging Face 加载，也可对 `run` 指定 `--model-dir`。输出包括各折选参、折外预测、训练日志和指标。

### 4. 结果复核与绘图

```bash
python scripts/plot_calce_formal_comparison.py
python scripts/analyze_calce_errors.py
python scripts/benchmark_calce_latency.py \
  --model-dir /path/to/Qwen3-1.7B \
  --output runs/calce_cost_anomalies_v1/latency.json
python scripts/plot_calce_story.py
```

完整比较图依赖已完成的 CPU 与 Qwen3 实验。延迟复测需准备固定版本的本地 Qwen3 基座并替换示例模型路径，同时保留外层适配器和 MLP 模型文件，并在具备所需硬件的环境中执行。原始工作簿用于复核具体循环；中文报告图可用 `plot_calce_report_cn.py` 另行生成。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `scripts/` | 工作簿预处理、数值编码、Chat SFT 构造、模型训练、评估和绘图 |
| `configs/` | Qwen3 单折试验与正式实验配置 |
| `protocol/` | 冻结清单、正式评估协议和数据校验和 |
| `docs/` | 实验方法、特征与提示词、耗时及异常分析 |
| `requirements*.txt` | CPU 和 Qwen3 依赖 |

- [实验方法](docs/CALCE_实验方法.md)
- [特征与提示词](docs/CALCE_特征与提示词.md)
- [耗时与异常分析](docs/CALCE_耗时与异常分析.md)

## 许可与数据

仓库代码以 [MIT 许可证](LICENSE) 发布。CALCE 工作簿由原数据提供方发布，Qwen3 权重由模型发布方提供，两者均适用各自的使用条件。仓库提供代码、配置和复现所需的校验元数据。原始数据、样本级产物、模型权重与本地运行记录均在下载或运行后留在本地。
