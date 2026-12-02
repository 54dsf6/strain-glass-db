# StrainGlassDB

**金属应变玻璃合金全溯源实验数据库、防泄漏跨家族外推基准与 Eshelby 局域应力标度律**

[English](README.md) | **简体中文** | [完整技术论文（npj 体例）](paper/manuscript.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24755426.svg)](https://doi.org/10.5281/zenodo.24755426)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)](https://www.python.org/downloads/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![Release](https://img.shields.io/badge/version-v2.10-2ea44f.svg)](AUDIT_GUIDE.md)
[![Blind DMA Seal](https://img.shields.io/badge/Blind%20DMA-SHA--256%20Sealed-blue.svg)](docs/BLIND_DMA_PROTOCOL.md)

---

## 项目简介

**StrainGlassDB** 是一个面向**金属铁弹性应变玻璃（Strain Glass, STG）合金**的开源、严格原文溯源实验数据库与可复现机器学习/物理标度律研究框架。`data/curated/` 中的每一条实验数据均直接溯源至原始实验论文（包含 `doi`、精确页码/图号以及逐字原文摘录 `evidence_quote`，严格零二手转引），并通过自动化物理一致性校验与双向外键校验（`0 errors`）。

本项目核心包含四部分内容：

1. **四表关系型全溯源实验数据库（`data/curated/`）**：
   - **`sources.csv`**：**157 条文献记录 / 156 个唯一 DOI**（`107` 篇全文提取、`26` 篇非实验排除、`10` 篇非金属/超范围排除、`14` 篇无本地 PDF 待补）。
   - **`samples.csv`**：**469 条验证样品记录**，覆盖 **107 篇论文、9 个合金家族、50 个统一化学体系**；严格区分 **Track-1 点缺陷机制（`320` 条）** 与 **Track-2 非点缺陷/复合机制（`149` 条：`53 hybrid`、`50 nanoprecipitate`、`33 cold_work_dislocation`、`13 multicomponent_hea`）**，并显式标注 `series_id`、Vogel–Fulcher 证据等级 `stg_evidence_tier`、马氏体转变分支 `Ms_branch` 与升降温测试口径 `Ms_scan_mode`。
   - **`systems_xc.csv`**：**30 条系统成分掺杂的 MT → STG 临界浓度 *x*<sub>c</sub> 序列**，覆盖 **6 个合金家族**（`21` 条 Track-1 `core_vf_clean` [其中 `XC_007, XC_023, XC_024` 使用文献锚点宿主 *M*<sub>s</sub>，`XC_011, XC_012, XC_026` 下端为保留宏观 MT 的 `Crossover` 样本]、`27` 条 Track-1 `point_defect`、`3` 条 Track-2），包含保守括区覆盖半径与同系列端点外键。
   - **`elastocaloric.csv`**：**55 条弹热效应与超弹性滞回记录**，覆盖 **26 篇独立文献**，并按加载模式严格分层（拉伸 `tension` 32 条，压缩 `compression` 23 条）。

2. **六级防泄漏外推基准梯队（`fig1`）**：
   - 将常规非分组基线（**Random 5-Fold**）与五类非严格嵌套分组外推轴（**Formula-Grouped**、**真 Leave-One-Source [零 DOI 重叠]**、**LOSO [零成分重叠]**、**Leave-One-BaseSystem**、**LOFO [留一合金家族]**）进行同模型对比。
   - 定量揭示纯成分随机森林（RF）在 `MT vs STG` 分类上从随机 5 折的 `0.902` ROC-AUC 断崖崩塌至跨家族 LOFO 的 **`0.439`**（低于随机猜测），在 Vogel–Fulcher 冻结温度 *T*<sub>0</sub> 回归上从 `+0.53` 崩塌至 **`-0.45` (*R*<sup>2</sup>)**。

3. **紧凑可解释的 Eshelby 局域应力标度律（`fig2`, `fig3`）**：
   - 仅使用母相热力学相变驱动势 *M*<sub>s</sub><sup>host</sup>/*T*<sub>m</sub><sup>host</sup> 与 Eshelby 局域弹性错配应力尺度 *G*<sub>host</sub> · *δr*（无需任何实验斜率 |d*M*<sub>s</sub>/d*x*|），固定的 2 参数纯尺寸标度律 `Eshelby_Homologous_Size` 在 Track-1（*N* = 27）6 家族 LOFO 上达到 ***R*<sup>2</sup> = `0.649`、MAE = `1.90 at.%`**（`core_vf_clean` *N* = 21：*R*<sup>2</sup> = `0.646`、MAE `1.95`）；3-律集成 OOF 达到 **MAE = `1.79 at.%`、*R*<sup>2</sup> = `0.682`、Q90 = `3.058 at.%`**，且严格嵌套外折覆盖率达到 **`24/27`（88.9%）**，显著优于黑箱 RF/GBDT 的 LOFO 表现（*R*<sup>2</sup> = `0.115–0.148`）。
   - **宿主锚定跨家族相界排序（*N* = 147 条显式 `series_id` 路径样本，0 条偏离路径样本）**：在不拟合任何样本相态标签的前提下，仅用训练家族拟合出的 *x*<sub>c</sub> 标度加上固定无量纲阈值 ξ̂ = Δ*x* / *x̂*<sub>c</sub> ≥ 1，即可将跨家族 `MT vs STG` 判别的 LOFO ROC-AUC 从纯成分 RF 的 **`0.556`** 提升至 **`0.874`**（剔除宿主 `dx > 0` 仍达 **`0.835`**，Macro-F1 **`0.789`**），达到或超过严格同输入 3 特征监督逻辑回归（`0.861 / 0.840`，Macro-F1 `0.753`）。
   - 符号搜索选择偏差（5 命名物理比 `0.602` / 20 有序池 `0.602` / 98 全量搜索 `0.339`）与高 *M*<sub>s</sub> 杠杆敏感性均完整公开于 `results/week3_xc_leverage_sensitivity.csv`。

4. **SHA-256 加密预注册的前瞻性盲测 DMA 基准协议（`v2.10`，`fig6`）**：
   - 筛选出 4 组在整理库（157 篇文献）及 OpenAlex 930 篇应变玻璃文献检索中均为 0 命中的无贵金属新体系（`BLD_001` `Ti78-xNb22Mox`、`BLD_002` `Ti78-xNb22Fex`、`BLD_003` `Ti42Zr8Ni50-xFex`、`BLD_004` `Ni55-xCuxFe18Ga27`，共 **24 枚基础锭 / 23 炉独立熔炼**，重点包含未见家族 `Beta-Ti` 同宿主 Mo vs Fe 对比）。
   - 配套校验和封存的**唯一权威可执行裁决模块** `src/strainglassdb/blind_scoring.py`（含 Stage-0 宿主门控、`±0.30 at.%` EDS 成分容差裕量、硬性平移上限与完备互斥三态裁决树），并封存于 `results/blind_dma_predictions.json`（SHA-256：`0172a7121badbda44f76b83e39a63dc9ee4634ec2ea25aa35c6a1345d59c2007`）。

---

## 核心图表总览

### 图 1 · 六级外推梯队：为什么随机交叉验证在跨合金家族外推时会彻底失效
![六级外推梯队](results/figures/fig1_leakage_ablation.png)

### 图 2 · Eshelby 局域应力 *x*<sub>c</sub> 标度律与 Tier-B 热力学斜率诊断一致性检验
![临界浓度标度律](results/figures/fig2_xc_universal_scaling.png)

### 图 3 · 宿主锚定跨家族（LOFO）相界排序与严格折外 SHAP 特征归因
![跨家族相界排序与SHAP](results/figures/fig3_lofo_rescue_and_shap.png)

### 图 6 · SHA-256 加密预注册的前瞻性盲测 DMA 合金组合（`v2.10`）
![前瞻盲测DMA组合](results/figures/fig6_blind_dma_preregistration.png)

<details>
<summary><b>点击展开更多诊断图表（图 4：冻结温度 T0 家族分布与混杂诊断；图 5：加载模式分层的弹热与滞回权衡）</b></summary>

#### 图 4 · Vogel–Fulcher 冻结温度 *T*<sub>0</sub> 的跨家族分离与电负性家族混杂审计
![T0家族诊断](results/figures/fig4_t0_family_diagnostics.png)

#### 图 5 · 弹热工作温区与加载模式（拉伸 vs 压缩）分层的应力滞回分布
![弹热与滞回权衡](results/figures/fig5_elastocaloric_tradeoff.png)

</details>

---

## 仓库目录结构

```text
strain-glass-db/
├── README.md                    # 英文主页
├── README.zh-CN.md              # 中文主页（本文档）
├── paper/manuscript.md          # 完整学术论文手稿（按 npj Computational Materials 体例撰写）
├── DATASHEET.md                 # 数据集规范说明（Datasheet for Datasets：边界、溯源与局限性）
├── AUDIT_GUIDE.md               # 独立复现与对抗性审查清单
├── CITATION.cff                 # 机器可读引用元数据（GitHub / Zenodo）
├── LICENSE                      # 双许可：代码 MIT + 整理数据集/文档 CC BY 4.0
├── .github/workflows/ci.yml     # GitHub Actions 自动化校验、SHA-256 验签、pytest 与隐私检查
├── docs/
│   ├── SCHEMA_AND_PROTOCOL.md   # 四表关系模式、物理校验规则与防泄漏 CV 协议
│   ├── EXTRACTION_SOP.md        # 原始文献人工提取与防幻觉操作规范
│   └── BLIND_DMA_PROTOCOL.md    # 由冻结 JSON 自动同步生成的盲测合成与 DMA 裁决 SOP
├── data/
│   ├── curated/                 # 核心全溯源 CSV：sources, samples, systems_xc, elastocaloric
│   ├── processed/               # 物理特征矩阵（469 样品、30 序列；100% 混合焓覆盖）
│   └── raw/                     # 文献缺口审计与去重增补清单
├── src/strainglassdb/
│   ├── schema.py                # Pydantic v2 物理校验器与冶金化学式解析器
│   ├── elements.py              # 元素物理常数与 Takeuchi–Inoue (2005) Miedema 混合焓表
│   ├── featurize.py             # 成分、主-掺杂与 Eshelby 局域应力场描述符
│   ├── loso.py                  # 防泄漏分组 CV、零成分重叠防护、无头 SHAP 与有界 1D 剖面拟合
│   └── blind_scoring.py         # 校验和封存的可执行 Stage-0 门控与盲测裁决纯函数
├── scripts/
│   ├── 01_ingest_zotero.py      # 本地 Zotero 文献目录梳理与分级脚本（仅流程透明）
│   ├── 02_extract_pdf_text.py   # PyMuPDF 分页文本提取工具（版权 PDF 本身绝不入库）
│   ├── 03_validate_db.py        # 严格模式校验、物理边界、双向外键与括区覆盖强校验
│   ├── 04_featurize.py          # 由 curated CSV 一键重算物理特征矩阵
│   ├── 05_train_loso.py         # 运行 LOSO/LOFO 基准、SHAP 与符号标度律搜索
│   ├── 06_week3_benchmark_and_figures.py  # 六级梯队、LOFO 相界排序、杠杆敏感性与图 1–5
│   ├── 07_freeze_blind_predictions.py     # 生成/验签 SHA-256 盲测封存与图 6
│   └── 08_build_review_bundle.py          # 构建零隐私泄露独立审查包与 SHA-256 清单
├── tests/
│   └── test_pipeline.py         # 自动化测试套件（7/7 PASS，严格只读无 /tmp 沙箱安全）
└── results/                     # 基准评估表/JSON、盲测封存与 6 张 300-DPI 出版级图表
```

---

## 快速安装与一键复现

环境要求：**Python 3.12** 与 [`uv`](https://docs.astral.sh/uv/)（或常规 `pip install -e .`）：

```bash
# 1. 安装锁定的 Python 3.12 依赖环境
uv sync --frozen --python 3.12

# 2. 校验数据库完整性（模式、开尔文/原子比、VF Tg>T0、双向外键与括区覆盖）
uv run python scripts/03_validate_db.py
# 预期输出：valid: true, error_count: 0, warning_count: 2（2 条真实跨文献工艺差异预警）

# 3. 校验前瞻性盲测 DMA (v2.10) 的 SHA-256 密码学封存（只读/无临时目录安全）
MPLCONFIGDIR=/nonexistent uv run python scripts/07_freeze_blind_predictions.py --verify
# 预期输出：PASS: SHA-256 seal verified (0172a7121badbda44f76b83e39a63dc9ee4634ec2ea25aa35c6a1345d59c2007)

# 4. 运行全套自动化单元测试（7/7 PASS，含 12 组对抗反例验证）
MPLCONFIGDIR=/nonexistent uv run pytest -v --capture=sys -p no:cacheprovider

# 5. （可选全量重算）重新生成特征矩阵、LOSO/LOFO 报告与图 1–5
uv run python scripts/04_featurize.py
uv run python scripts/05_train_loso.py --group-col alloy_system --track point_defect
uv run python scripts/05_train_loso.py --group-col alloy_family --track point_defect
uv run python scripts/06_week3_benchmark_and_figures.py
```

---

## 快速示例：用冻结的 Eshelby 标度律预测新合金 *x*<sub>c</sub>

```python
import json
from strainglassdb.featurize import featurize_host_dopant

# 示例：预测未见家族 Beta-Ti 宿主 Ti78Nb22（假设 Ms_host = 340 K）中 Mo 替 Ti 的临界浓度 x_c
hd = featurize_host_dopant("Ti78Nb22", dopant_species="Mo", replaced_species="Ti")
params = json.loads(open("results/blind_dma_predictions.json").read())["frozen_model_parameters_track1_N27"]

ms_host = 340.0
preds = {}
for name, p in params.items():
    num = ms_host / hd["host_Tm_mean_K"] if p["num_col"] == "host_Ms_over_Tm" else ms_host
    den = hd["eshelby_r_GPa"] if p["den_col"] == "eshelby_r_GPa" else hd["eshelby_potency_GPa"]
    preds[name] = p["full_a"] * num / (den + p["full_c"])

xc_ens = sum(preds.values()) / len(preds)
print(f"预测临界浓度 x_c = {xc_ens:.2f} at.%（经验 Q90 误差带：[{max(0.2, xc_ens-3.058):.2f}, {xc_ens+3.058:.2f}] at.%）")
```

> **适用范围提示**：上述 *x*<sub>c</sub> 标度律适用于**单相固溶点缺陷单调压制马氏体（Track-1, d*M*<sub>s</sub>/d*x* < 0）**体系；对于纳米析出相主导（如富镍 Ni-Ti-Zr 中的 Ni<sub>4</sub>Ti<sub>3</sub>/H-phase）或冷轧位错诱导（Track-2）体系，以及跨全新合金家族的 *T*<sub>0</sub> 精确预测，请先查阅 [`DATASHEET.md`](DATASHEET.md) 第 4 节关于适用边界与杠杆敏感性的透明说明。

---

## 开源许可与引用方式

- **源代码**（`src/`, `scripts/`, `tests/`）：[MIT License](LICENSE)
- **整理实验数据与文档**（`data/`, `docs/`, `results/`）：[CC BY 4.0](LICENSE)
- **引用声明**：若您的研究使用了 StrainGlassDB 的代码、数据或盲测协议，请通过 [`CITATION.cff`](CITATION.cff)（[DOI: 10.5281/zenodo.24755426](https://doi.org/10.5281/zenodo.24755426)）引用本仓库，**并请同时引用 `data/curated/sources.csv` 中对应 `doi` 的原始实验文献**。文献检索元数据鸣谢 [OpenAlex](https://help.openalex.org/)。
