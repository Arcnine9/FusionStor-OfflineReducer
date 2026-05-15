# Tensor Lifecycle Visualization

本目录包含两个深度学习模型（ResNet、InceptionV3）的张量（Tensor）生命周期原始数据，以及用于解析数据并绘制分析图表的 Python 脚本和一键运行的 Bash 脚本。

---

## 目录结构

```
.
├── data/                                           # 原始数据目录
│   ├── ResNet_tensor_lifecycle.txt                 # ResNet 张量生命周期原始数据
│   └── InceptionV3_tensor_lifecycle.txt            # InceptionV3 张量生命周期原始数据
│
├── figures/                                        # 生成的图片保存目录
│   ├── ResNet_tensor_inactive_periods_cdf_exclude_zero.png
│   ├── ResNet_tensor_size_vs_inactive_time.png
│   ├── InceptionV3_tensor_inactive_periods_cdf_exclude_zero.png
│   └── InceptionV3_tensor_size_vs_inactive_time.png
│
├── lifecycle_CDF.py                                # 数据解析脚本：将原始 txt 解析为 CSV
├── draw_lifecycle_CDF.py                           # 绘图脚本：绘制非活跃时间 CDF 分布图
├── draw_size_time.py                               # 绘图脚本：绘制张量大小 vs 非活跃时间散点图
├── draw_tensor_lifecycle.sh                        # 一键运行入口脚本
├── README.md                                       # 本说明文件
│
├── ResNet_parsed_tensor_lifecycle.csv              # ResNet 解析后的中间数据（示例已生成）
└── InceptionV3_parsed_tensor_lifecycle.csv         # InceptionV3 解析后的中间数据（示例已生成）
```

---

## 数据说明

### 实验配置参数来源

本目录下的张量生命周期数据来源于 `FusionStore/OfflineReducer` 模拟器的执行结果。两个模型对应的模拟器配置文件及关键参数如下：

| 参数 | ResNet | InceptionV3 |
|------|--------|-------------|
| **配置文件** | `src/configs/ResNet.config` | `src/configs/Inception.config` |
| **模型** | ResNet-152 | InceptionV3 |
| **Batch Size** | 128 | 128 |
| **输入尺寸 (H×W)** | 224 × 224 | 299 × 299 |
| **线程数** | 128 | 128 |

> 注：原始张量生命周期文件由模拟器在分析模式（`pure_analysis_mode = 0`）下执行后导出，记录了训练过程中每个张量的诞生、销毁及非活跃区间信息。

### 原始数据格式 (`*_tensor_lifecycle.txt`)

每行记录一个张量的生命周期信息，字段以空格分隔：

| 字段 | 说明 |
|------|------|
| `tensor_id` | 张量唯一标识 |
| `size_B` | 张量大小（字节） |
| `birth_kid` | 张量诞生时的 kernel ID |
| `death_kid` | 张量销毁时的 kernel ID（`-1` 表示未销毁） |
| `hidden_interval_num` | 非活跃区间数量 |
| `(start_kid,end_kid,duration_us)...` | 非活跃区间详情（多个区间以 `)(` 连接），仅在 `hidden_interval_num > 0` 时存在 |

**示例行：**
```
20 102760448 3 1385 3 (5,12,5434.62) (13,1370,1.23544e+06) (1371,1384,29259.1)
```
表示：tensor_id=20，大小 102760448 字节，birth=3，death=1385，共有 3 段非活跃区间，总非活跃时间为三段 duration 之和。

### 解析后数据格式 (`*_parsed_tensor_lifecycle.csv`)

由 `lifecycle_CDF.py` 解析生成，包含以下列：

| 列名 | 说明 |
|------|------|
| `tensor_id` | 张量唯一标识 |
| `size_B` | 张量大小（字节） |
| `birth_kid` | 诞生 kernel ID |
| `death_kid` | 销毁 kernel ID |
| `hidden_interval_num` | 非活跃区间数量 |
| `inactive_time` | **总非活跃时间（µs）**，由所有区间 duration 求和得到 |

---

## 脚本说明

### 1. `lifecycle_CDF.py` — 数据解析

将原始 `.txt` 文件解析为结构化的 `.csv` 文件，并自动计算每个张量的总非活跃时间。

**命令行参数：**
```bash
python lifecycle_CDF.py -i <输入txt路径> -o <输出csv路径>
```

### 2. `draw_lifecycle_CDF.py` — CDF 分布图

绘制张量**总非活跃时间**的累积分布函数（CDF）图。
- 横轴：CDF（%）
- 纵轴：非活跃时间（µs，对数刻度）
- 仅统计 `inactive_time > 0` 的张量

**命令行参数：**
```bash
python draw_lifecycle_CDF.py -i <输入csv路径> -o <输出png路径> -m <模型名称>
```

### 3. `draw_size_time.py` — 大小-时间散点图

绘制张量**大小（字节）**与**非活跃时间（µs）**的散点图。
- 横轴：非活跃时间（µs，对数刻度）
- 纵轴：张量大小（字节，对数刻度）
- 仅统计 `inactive_time > 0` 的张量

**命令行参数：**
```bash
python draw_size_time.py -i <输入csv路径> -o <输出png路径> -m <模型名称>
```

### 4. `draw_tensor_lifecycle.sh` — 一键运行（推荐）

将上述三步串联，只需指定原始 `.txt` 文件即可自动生成中间 `.csv` 和两张 `.png` 图表。

**用法：**
```bash
./draw_tensor_lifecycle.sh <原始tensor_lifecycle.txt路径> [输出目录]
```

- 第一个参数：`tensor_lifecycle.txt` 的相对或绝对路径（**必填**）
- 第二个参数：图片输出目录（**可选**，默认为 `./figures`）

**示例：**
```bash
# 生成 ResNet 的两张图，图片自动保存到默认的 figures/ 目录
./draw_tensor_lifecycle.sh data/ResNet_tensor_lifecycle.txt

# 生成 InceptionV3 的两张图，图片自动保存到默认的 figures/ 目录
./draw_tensor_lifecycle.sh data/InceptionV3_tensor_lifecycle.txt

# 指定自定义输出目录
./draw_tensor_lifecycle.sh data/ResNet_tensor_lifecycle.txt ./my_output
```

**输出命名规则：**
- 中间数据：`<ModelName>_parsed_tensor_lifecycle.csv`（保存在脚本同级目录）
- CDF 图：`<ModelName>_tensor_inactive_periods_cdf_exclude_zero.png`（保存在输出目录）
- 散点图：`<ModelName>_tensor_size_vs_inactive_time.png`（保存在输出目录）

其中 `<ModelName>` 由输入文件名自动提取（例如 `ResNet_tensor_lifecycle.txt` → `ResNet`）。

---

## 环境依赖

- **Python** >= 3.8
- **pandas**
- **matplotlib**
- **numpy**

> **注意**：`draw_tensor_lifecycle.sh` 中默认指定的 Python 解释器路径为：
> ```
> /opt/miniconda3/envs/DNN-analyzer/bin/python
> ```
> 若在其他机器上运行，请根据实际情况修改脚本中的 `PYTHON_BIN` 变量，或确保当前环境的 `python3` 已安装上述依赖。

---

## 快速开始

```bash
cd /path/to/pics

# 方式一：使用一键脚本（推荐）
./draw_tensor_lifecycle.sh data/ResNet_tensor_lifecycle.txt
./draw_tensor_lifecycle.sh data/InceptionV3_tensor_lifecycle.txt

# 方式二：分步手动执行
python lifecycle_CDF.py -i data/ResNet_tensor_lifecycle.txt -o ResNet_parsed_tensor_lifecycle.csv
python draw_lifecycle_CDF.py -i ResNet_parsed_tensor_lifecycle.csv -o figures/ResNet_cdf.png -m ResNet
python draw_size_time.py -i ResNet_parsed_tensor_lifecycle.csv -o figures/ResNet_scatter.png -m ResNet
```

---

## 已包含的示例结果

本目录已预先用上述流程为 ResNet 和 InceptionV3 生成了完整的解析数据与可视化图表，可直接查看：

| 模型 | CDF 分布图 | 大小-时间散点图 |
|------|-----------|----------------|
| ResNet | `figures/ResNet_tensor_inactive_periods_cdf_exclude_zero.png` | `figures/ResNet_tensor_size_vs_inactive_time.png` |
| InceptionV3 | `figures/InceptionV3_tensor_inactive_periods_cdf_exclude_zero.png` | `figures/InceptionV3_tensor_size_vs_inactive_time.png` |
