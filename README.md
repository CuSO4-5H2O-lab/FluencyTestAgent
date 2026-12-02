# FluencyTestAgent

面向内窥镜上线前测试的**离线录像卡顿 / 丢帧 / 冻结自动化质检辅助系统**，基于 LangGraph 编排多层音视频检测工具与可选 LLM 复核总结，帮助测试人员快速定位长录像中的流畅度异常（不涉及花屏等图像画质检测）。

## 核心能力

1. **第一层：免解码 PTS 提取与多维时域筛查**
   - **丢帧与卡顿段聚合**：优先通过 `ffprobe -show_entries packet=pts_time` 免解码提取并按显示序排序（兼容 B 帧，缺失时自动回退帧级解析），基于帧间 PTS 中位数（避免 `avg_frame_rate` 失真），支持传入正常基线视频按 $\max(1.5,\; 1.1 \times P_{99.9}/P_{50})$ 自适应标定容差倍率（按文件指纹 `lru_cache` 缓存），并将相邻丢帧聚合成卡顿段、标记 $\ge 2\text{s}$ 的 PTS 长间隔。
   - **全局低帧率校验**：结合 `--baseline` 推断帧率或 `--expected-fps` 标称帧率，检出整段录像降帧率（防止自序列中位数漂移漏报）。
   - **轻度/渐进式卡顿检测（鲁棒 CUSUM）**：采用中位数 + 归一化 MAD + 5% 帧周期下限 + Winsorized 截断（`z_clip=6.0, k=1.5, h=10.0`），专门捕捉未达到 `1.5x` 丢帧阈值但持续发生的轻微掉帧（如 30fps 滑落至 24fps）。
2. **第二层：与 PTS 独立的视觉冻结初筛**
   - 即使检出 PTS 丢帧也不会短路冻结筛查；基于真实容器 PTS 对齐（`CAP_PROP_POS_MSEC` + 指数回退防 seek 过头）、OpenCV 硬件解码加速（自动回退软解）、按帧率自适应抽样步长（目标 ~6Hz：30fps 步长 5、60fps 步长 10、低帧率步长 1）与 `320px` 下采样，使用 **SSIM ≥ 0.97 且 像素 MAE ≤ 1.5（持续 ≥ 0.5s）** 双指标筛查重复帧冻结，避免正常慢动/支架静置画面误报。
3. **第三层：多来源合并窗口单遍流式精验**
   - 按来源（丢帧 / 渐进卡顿 / 疑似冻结）独立配额并合并重叠区间（单窗上限 4s），采用 **O(1) 内存单遍流式读取**，在 `640px` 尺度同步计算 OpenCV 盒式滤波等价 SSIM、像素 MAE、近重复帧占比与还原像素尺度后的 Farneback 稠密光流，将疑似冻结细分为 **确认冻结（`confirmed_freeze`）** 与 **疑似静置画面（`static_scene`）**，并透传局部解码异常避免误降级。
4. **质检判定与测试工作流输出**
   - 自动输出 **`PASS / REVIEW / FAIL / INCONCLUSIVE`** 四级判定结论与全量异常时间表（元数据/PTS/解码失败时绝不静默落为 `PASS`，而是明确判为 `INCONCLUSIVE` 或保守兜底）；
   - 支持单文件或目录并发批量扫描（`--workers`、`--summary-only`）、`--no-llm` 纯离线快速模式、`--json-out` 结构化报告导出（含精验光流指标）；
   - 可选调用 LLM 生成面向测试人员的异常模式归纳、优先复核建议与一句话缺陷单摘要（未配置环境变量或 API 异常时自动降级保留客观报告）。

## 环境要求

- Python >= 3.12
- FFmpeg / ffprobe（需在系统 `PATH` 中）
- [uv](https://docs.astral.sh/uv/) 包管理器

## 安装与配置

```powershell
uv sync
```

如需启用 LLM 辅助复核建议，在项目根目录创建 `.env` 文件（若使用 `--no-llm` 纯离线模式则无需配置）：

```env
LLM_BASE_URL=https://your-openai-compatible-endpoint/v1
LLM_API_KEY=your_api_key
LLM_MODEL=your_model_name
```

## 使用方式

```powershell
# 1. 检测单个视频（默认 1.5x 容差 + 启用 LLM 复核建议）
uv run main.py data/test1_gap.mp4

# 2. 指定正常基线视频（自适应标定 PTS 容差 + 自动推断期望帧率做全局低帧率校验）
uv run main.py data/test1_dropped.mp4 --baseline data/test1_30fps.mp4

# 3. 直接指定设备标称期望帧率
uv run main.py data/test1_dropped.mp4 --expected-fps 30

# 4. 纯离线快速检测并导出结构化 JSON 报告
uv run main.py data/test1_gap.mp4 --baseline data/test1_30fps.mp4 --no-llm --json-out report.json

# 5. 并发批量扫描整个目录并仅输出汇总与异常项 + JSON
uv run main.py data/ --baseline data/test1_30fps.mp4 --no-llm --workers 4 --summary-only --json-out batch_report.json
```

## 实测效果与性能优化

### 1. 20 支全量真值基准回归（30/60fps、4K 长片、混合异常与损坏文件）

使用 `uv run python run_benchmark.py --workers 4` 在 [benchmark_manifest.json](benchmark_manifest.json) 上实测对比（4 并发，`--no-llm`）：

- **判定一致率**：**20 / 20（100.0%）**，四级结论全覆盖（`PASS: 8 | FAIL: 9 | REVIEW: 1 | INCONCLUSIVE: 2`）；
- **缺陷检出指标**：`Precision = 100.0%`、`Recall = 100.0%`、`F1 = 100.0%`、`FPR = 0.0%`；
- **端到端耗时优化**：总墙钟耗时由 **1389.81s（23.2 分钟）降至 190.40s（3.2 分钟），整体提速 7.30x**（单支 6.2GB 4K 长片提速 **15.5x**）。

| 代表视频 | 规格 / 场景 | 优化前 | 优化后 | 提速 | 精验光流 `flow_mean` |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `real_30fps.mp4` | 6.2GB 4K 311Mbps 正常长片（159s） | 1389.0s | **89.52s** | **15.5x** | - |
| `test6_30fps.mp4` | 1.1GB 4K 正常长片（555s） | 1067.6s | **172.08s** | **6.2x** | - |
| `test1_sustained.mp4` | 1080p 丢帧精验 | 103.7s | **5.92s** | **17.5x** | `1.0294` |
| `test8_oneFreeze_30fps-.mp4` | 1080p 30fps 真实冻结 | 219.1s | **19.42s** | **11.3x** | `0.0114` |
| `test5_TwoFreeze_30fps.mp4` | 1080p 30fps 两段真实冻结 | 402.1s | **52.78s** | **7.6x** | `0.0236 / 0.0254` |
| `test7_oneFreeze_60fps.mp4` | 1080p 60fps 真实冻结 | 229.9s | **40.98s** | **5.6x** | `0.0045` |
| `test8_static_review_30fps.mp4` | 准静止慢漂移边界样本（`REVIEW`） | - | **9.56s** | - | `0.2042` (`static_scene`) |

### 2. 外部公开数据集泛化测试（`SJTU_Video`，360 支 `.avi`）

在未参与调参的外部内窥镜数据集（360 支 `384×352`、25fps、`mpeg4` 编码 `.avi`）上执行批量扫描（`--expected-fps 25 --no-llm --workers 6`）：

- **吞吐与稳定性**：**86.55s** 完成 360 支扫描（平均 **0.24s / 支**），零崩溃、零 `INCONCLUSIVE`；
- **时域检测泛化**：PTS 丢帧 / 卡顿 / 渐进卡顿 / 全局低帧率 **360 / 360 零误报**；
- **整体分布**：`PASS: 336 (93.3%) | REVIEW: 8 (2.2%) | FAIL: 16 (4.4%)`；
- **定位到的已知局限（后续迭代方向）**：对 24 支非 `PASS` 样本做像素与 LLM 复核后确认，16 支 `FAIL` 实为正常慢动短暂静止而非重复帧卡死。根因在于 `CONFIRMED_FREEZE_FLOW_MAX = 0.15` 基于 1080p（`1920px`）像素尺度标定，落到 `384px` 低清视频上光流像素位移缩小 5 倍（降至 `0.063~0.138`，换算至 1080p 等效光流实为 `0.32~0.59`，与真实冻结 `0.0045~0.0379` 相差近一个数量级），叠加 `SSIM = 0.98` 硬阈值边界与 `MAE <= 1.0 or near_dup_ratio >= 0.5` 组合造成误判。后续按统一参考宽度归一化光流并收紧近重复帧占比门槛即可消除该类跨分辨率误报。

## 目录结构

```text
FluencyTestAgent/
├── main.py                         # CLI 入口（单文件 / 并发批量目录 / --no-llm / --json-out）
├── run_benchmark.py                # 全量真值基准回归与基线加速比评测脚本
├── benchmark_manifest.json         # 20 支回归基准集的分组基线与预期真值清单
├── agent/
│   ├── state.py                    # AgentState 状态定义
│   ├── graph.py                    # LangGraph 状态图与异常路由
│   └── nodes/
│       ├── probe_node.py           # 元数据探测节点
│       ├── screening_node.py       # PTS 粗筛（丢帧 / 卡顿 / 长间隔 / 低帧率 / CUSUM）
│       ├── ssim_screening_node.py  # 帧率自适应下采样 SSIM + MAE 双指标冻结初筛
│       ├── refine_node.py          # 单遍流式 SSIM + 光流精验、冻结分级与错误透传
│       ├── reasoning_node.py       # LLM 测试复核建议（含超时与异常降级）
│       └── report_node.py          # 文本报告、四级判定与含光流指标的结构化摘要
├── tools/
│   ├── _subprocess_utils.py        # ffprobe / ffmpeg 子进程封装
│   ├── _video_utils.py             # 基于真实容器 PTS 的帧读取器（硬件加速 + 防 seek 过头）
│   ├── probe.py                    # 视频基础元数据提取
│   ├── frame_drop.py               # 免解码 packet 级 PTS 提取、基线缓存标定与全局低帧率校验
│   ├── stutter.py                  # 卡顿段聚合与 PTS 长间隔检测
│   ├── cusum_detect.py             # 鲁棒 Winsorized CUSUM 渐进卡顿检测与蒙特卡洛标定
│   ├── ssim.py                     # OpenCV 等价 SSIM / 像素 MAE / 近重复帧占比计算
│   └── optical_flow.py             # Farneback 稠密光流幅度与跳变检测
├── tests/
│   ├── test_tools.py               # 工具层单元测试
│   └── test_agent.py               # 状态图与端到端回归测试（@pytest.mark.llm 隔离）
└── compare_cusum.py                # CUSUM 与经验阈值对比实验脚本
```

## 运行测试

```powershell
# 运行全部离线回归测试（不请求外部真实 LLM 接口）
uv run pytest -m "not llm" -v

# 运行包含真实 LLM 调用在内的全量测试（需已配置 .env）
uv run pytest -v

# 运行全量真值基准回归（支持 --quick 跳过 4K 长片快速冒烟，自动输出指标与基线加速比）
uv run python run_benchmark.py --quick
uv run python run_benchmark.py --workers 4 --json-out full_test_report.json
```

## 版本更新

### v0.2.0（2026-12-02）— 离线质检全链路升级与 4K 性能优化

相比 `v0.1.0`（Phase 1-3 MVP）的核心升级：

- **三层检测架构完善**：新增独立视觉冻结初筛节点（`ssim_screening_node.py`，解除 PTS 丢帧对冻结筛查的短路）与多来源合并窗口精验节点（`refine_node.py`），将疑似冻结进一步区分为 `confirmed_freeze` 与 `static_scene`，并实现全链路错误透传与 `PASS / REVIEW / FAIL / INCONCLUSIVE` 四级判定。
- **时域与视觉算法增强**：
  - 新增基线分位自适应 PTS 容差标定（$\max(1.5,\; 1.1 \times P_{99.9}/P_{50})$）与全局低帧率校验；
  - 新增鲁棒 Winsorized CUSUM（`tools/cusum_detect.py`），捕获亚阈值渐进掉帧（如 30→24fps）；
  - 新增基于真实容器 `CAP_PROP_POS_MSEC` 与指数回退机制的帧读取器（`tools/_video_utils.py`），解决 OpenCV 在 VFR/丢帧视频上 seek 错位问题；
  - 初筛改用跨帧率自适应步长（~6Hz）与 `SSIM + MAE` 双指标，精验补充 SSIM 冻结窗断裂点护栏与光流结构化落盘。
- **4K 性能提速 7.3x**：PTS 提取改用免解码 `packet=pts_time` + 显示序排序（单步提速 ~200x）、基线标定增加文件指纹 `lru_cache` 缓存、启用 OpenCV 硬件解码自动回退、用 OpenCV 盒式滤波等价替代 `skimage` SSIM、精验改为 O(1) 内存单遍流式读取；20 支全量基准集总耗时从 **1389.81s 降至 190.40s**（6.2GB 4K 长片 `1389.0s → 89.52s`，提速 **15.5x**）。
- **工程化与回归基准建设**：
  - `main.py` 新增目录并发批扫（`--workers`、`--summary-only`、`--baseline`、`--expected-fps`、`--no-llm`、`--json-out`）与 LLM 降级兜底；
  - 新增 20 支全量真值基准集与评测脚本（`benchmark_manifest.json`、`run_benchmark.py`，判定一致率 20/20），扩充 45 项 `pytest` 用例并引入 `@pytest.mark.llm` 隔离；
  - 完成 360 支外部 `SJTU_Video`（`.avi`，25fps）泛化压测（86.55s，PTS 零误报），记录跨分辨率光流尺度局限；
  - 将整个 `data/` 目录与 `.env` 纳入 `.gitignore`，不再追踪测试视频与密钥文件。

### v0.1.0 — 初始 MVP

- 完成基于 LangGraph 的 Phase 1-3 视频卡顿检测原型，集成 `ffprobe` 元数据探测、基础 PTS 丢帧/卡顿粗筛、局部 SSIM/光流工具与 LLM 总结节点。
