# 基于 YOLO11 + ByteTrack 的车辆检测、跟踪与越线计数系统

> 计算机视觉课程项目 —— 在开源目标检测项目 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
> 基础上完成的端到端功能扩展：**车辆检测 → ByteTrack 多目标跟踪 → 虚拟检测线越线计数 → 可视化 / 统计 / 交互界面**。
>
> **本仓库地址**：<https://github.com/gcjgcj1762828151/yolo11-vehicle-counter>

![系统架构](results/figures/fig_architecture.png)

## ✨ 在原项目基础上扩展了什么

Ultralytics 官方示例只演示了单帧/视频 **目标检测**（`model.predict`）。本项目在其之上实现了完整的交通流统计应用：

| 模块 | 说明 |
|---|---|
| **检测** | 调用 YOLO11（n/s/m 可选）检测 COCO 车辆四类：car / motorcycle / bus / truck |
| **多目标跟踪** | 集成 `model.track` + ByteTrack，并提供针对车辆场景调优的自定义跟踪器配置 [`configs/bytetrack_vehicle.yaml`](configs/bytetrack_vehicle.yaml)（延长 `track_buffer`、提高新轨迹阈值，减少遮挡下的 ID 跳变） |
| **越线计数（核心算法）** | 自研 `vehicle_counter.LineCounter`：基于带符号距离的**滞回带**状态机 + **有限线段相交**判定 + **最小确认帧数** + **亚帧级越线时刻插值**，支持任意方向、支持双向分别计数、支持同一车辆折返多次计数 |
| **统计与可视化** | 分方向/分车型计数、越线事件明细（时间、ID、车型、方向、位置、速度）、累计计数曲线、活动车辆曲线、标注视频（轨迹渐变尾迹、越线涟漪、中文 HUD）、JSON/PNG/MP4 输出 |
| **交互界面** | Gradio 网页应用 [`app.py`](app.py)：上传视频或选择内置示例，实时调节计数线位置、方向名称、置信度、滞回带宽等参数，查看标注视频、统计卡片、事件表与统计图 |
| **实验与验证** | 人工逐事件核验的真值 + 自动化事件匹配（TP/FP/FN/F1）、多模型对比、计数方法对比、置信度/滞回/线位置消融、跟踪器配置消融，一键复现 |
| **工程鲁棒性** | 解决 Windows 中文路径导致 `cv2.imread/VideoCapture` 失败的问题（ASCII 临时硬链接/中转）、自动下载脚本兼容受限网络（HF 镜像 / raw.githubusercontent） |

## 📁 项目结构

```
.
├── app.py                          # Gradio 交互界面
├── demo.py                         # 命令行演示脚本
├── requirements.txt
├── configs/
│   └── bytetrack_vehicle.yaml      # 面向车辆场景调优的 ByteTrack 配置
├── vehicle_counter/                # 核心功能包（对 Ultralytics 的扩展）
│   ├── geometry.py                 # 有向直线/线段相交几何工具
│   ├── counter.py                  # LineCounter 越线计数状态机
│   ├── pipeline.py                 # 检测+跟踪+计数+渲染 端到端流水线
│   ├── visualize.py                # 标注帧渲染 + 统计图表
│   └── utils.py                    # 中文路径兼容 I/O、视频信息
├── scripts/
│   ├── download_assets.py          # 下载权重与示例视频
│   ├── ground_truth.py             # 人工核验真值（28 起越线）
│   ├── diagnose_tracking.py        # 事件轨迹核查 + 漏计/重计自动排查
│   ├── run_experiments.py          # 全部实验一键复现
│   └── plot_results.py             # 生成报告图表
├── tests/
│   └── test_counter.py             # 14 个计数算法单元测试（纯 CPU，无模型依赖）
├── assets/                         # 示例视频（见下载脚本）
├── models/                         # YOLO11 权重（见下载脚本）
├── outputs/                        # 标注演示视频（运行时生成）
├── results/                        # 实验结果、统计图、核查拼图
└── docs/
    └── 实验报告.md                 # 完整实验报告
```

## 🚀 快速开始

### 1. 环境

- Windows / Linux，Python 3.10+
- 已测试环境：Python 3.12、PyTorch 2.5.1 + CUDA 12.1、Ultralytics 8.4.50、Gradio 6.20、RTX 4060 Laptop 8GB
- CPU 也可运行（速度较慢）

```bash
pip install -r requirements.txt
```

### 2. 准备权重与示例视频

```bash
python scripts/download_assets.py
```

脚本会从 `hf-mirror.com` 下载 `yolo11n/s/m.pt`，从 `raw.githubusercontent.com` 下载示例视频：

| 文件 | 内容 | 规格 |
|---|---|---|
| `assets/highway_spring.mp4` | **主实验视频**：双向高速公路车流（春季） | 1280×720，30fps，20s，601 帧 |
| `assets/highway_winter.mp4` | 双向高速公路（冬季，含大货车），泛化演示 | 1280×720，25fps，21.5s，538 帧 |
| `assets/overhead_road.mp4` | 俯拍道路（域外视角失败分析素材，见报告 4.7 节） | 768×432，12.5fps，30s |
| `assets/parking_lot.mp4` | 停车场（行人/自行车过滤演示） | 768×432，12fps，54s |

### 3. 运行单元测试

```bash
python -m pytest tests/test_counter.py -q     # 14 passed
```

### 4. 命令行演示

```bash
python demo.py --source assets/highway_spring.mp4 --model models/yolo11n.pt
```

输出：
- `outputs/demo_highway_spring.mp4` —— 带检测框、跟踪 ID、轨迹尾迹、计数线、中文 HUD 的标注视频（H.264）
- `results/demo_highway_spring.json` —— 完整统计与逐帧时间线
- `results/demo_highway_spring_stats.png` —— 累计计数曲线 / 活动车辆数 / 分类计数三联图

常用参数：`--model models/yolo11s.pt`、`--conf 0.25`、`--line-y 0.62`、`--line-x1 0.03 --line-x2 0.97`、`--hysteresis 6`、`--no-video`。

### 5. Gradio 网页界面

```bash
python app.py
# 浏览器打开 http://127.0.0.1:7860
```

支持选择 3 个内置示例或上传自己的视频，调整计数线纵/横位置、方向名称、置信度、滞回带宽与最小确认帧数，即时得到标注视频、计数卡片、越线事件表和统计图。

### 6. 复现实验与图表

```bash
python scripts/run_experiments.py all    # 模型对比 / 方法对比 / 消融 / 跟踪器对比
python scripts/diagnose_tracking.py     # 事件核查与漏计/重计排查
python scripts/plot_results.py           # 生成 results/figures/*.png
```

## 📊 核心实验结果（摘要）

主视频 `highway_spring.mp4`，默认计数线 y=0.62，人工核验真值 **28 辆**（上行 13 / 下行 15）。

### 模型对比（conf=0.25，RTX 4060 Laptop）

| 模型 | 参数量 | 权重 | 推理 FPS | 显存峰值 | 计数(上/下/总) | 误差 | 事件级 TP/FP/FN | F1 |
|---|---|---|---|---|---|---|---|---|
| YOLO11n | 2.62M | 5.4MB | 64.7 | 65.5MB | 12/15/**27** | −1 | 27/0/1 | 0.9818 |
| YOLO11s | 9.44M | 18.4MB | 75.8 | 120.2MB | 13/15/**28** | 0 | 27/1/1 | 0.9643 |
| YOLO11m | 20.09M | 38.8MB | 69.8 | 236.2MB | 13/16/**29** | +1 | 28/1/0 | 0.9825 |

### 计数方法对比（以 YOLO11n 为例，真值 28 辆）

| 方法 | 输出 | 相对误差 |
|---|---|---|
| M1 逐帧检测平均（不跟踪） | 3.79 辆/帧 | 量纲不同，无法得到车流量 |
| M2 跟踪 ID 去重（全画面） | 65 辆 | +132.1% |
| M3 跟踪 ID 过带去重（线附近 ±8% 带内） | 33 辆 | +17.9% |
| **M4 越线计数（本文方法）** | **27 辆** | **−3.6%** |

> 完整结果、漏计/重计原因分析、消融实验与结论见 [`docs/实验报告.md`](docs/实验报告.md)。

## 🧠 算法要点

```
anchor = 检测框中心
s(p)   = ((B-A) × (p-A)) / |B-A|          # 带符号距离（正/负表示计数线两侧）
状态机：仅当 |s| > h（滞回带宽）才更新 committed_side
当 committed_side 翻转：
    求运动线段 (p_prev → p_cur) 与计数线段 A→B 的交点参数 (t, u)
    若 0≤u≤1 且 轨迹帧数 ≥ min_hits：
        方向 = 旧侧符号决定，时刻 = t_prev + t·(t_cur - t_prev)（亚帧插值）
```

详细推导、失败模式分析与图表见实验报告。

## 📄 参考资料

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（AGPL-3.0）
- [ByteTrack](https://arxiv.org/abs/2110.06864) (ECCV 2022)
- 主视频来源：[FarzadNekouee/YOLOv8_Traffic_Density_Estimation](https://github.com/FarzadNekouee/YOLOv8_Traffic_Density_Estimation)
- 冬景视频来源：[Hassi34/traffic-monitoring-yolov8](https://github.com/Hassi34/traffic-monitoring-yolov8)
- 俯拍/停车场视频：[intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos)
