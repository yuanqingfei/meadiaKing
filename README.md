# MediaKing：说一句话，找到那张照片

MediaKing 是一个 Windows 软件。照片和视频放在自己电脑里，用平常说话的方式就能搜，例如「三年前在杭州吃火锅的照片」。
**全部在本机运行**：不用整理，不用打标签，不上传任何照片，装好后断网也能用。

[![搜索「春天在杭州拍的花」的结果](docs/site/search.jpg)](https://yuanqingfei.github.io/meadiaKing/)

**[下载 Windows 安装包](https://github.com/yuanqingfei/meadiaKing/releases/latest)** · **[看介绍和演示](https://yuanqingfei.github.io/meadiaKing/)** · **[完整使用说明](docs/USER_GUIDE.md)** · **[大库性能验收](docs/LARGE_LIBRARY.md)** · **[路线图](docs/ROADMAP.md)**

| 按地区查看，导出 Excel | 手机上搜索 |
| --- | --- |
| <img src="docs/site/places.jpg" width="560" alt="地点窗口，按地区列出照片数量"> | <img src="docs/site/phone.jpg" width="210" alt="手机上搜索「冬天在哈尔滨」的结果"> |

<sub>截图中的照片为演示素材，时间和地点是为演示设定的。作者和授权（CC BY-SA）见[介绍页](https://yuanqingfei.github.io/meadiaKing/)页脚。</sub>

## 核心特性

- **中文多维自然语言检索**：同时解析时间（相对日期、单日、年份、农历/公历节日、季节/时段）、地点（GeoNames 离线城市库）、类型（照片 / 视频 / 音频）与画面语义；视频自动抽帧并定位最佳时间点。
- **友好的结果浏览体验**：显示精确匹配总数，支持「加载更多」分页、低相关度提示分隔线、「折叠连拍」开关与灯箱连拍胶片条，页内灯箱支持 `←` / `→` / `Esc` 浏览。
- **本地人物识别**：在本机找出照片和视频里的人并自动分组，命名后可直接搜索「妈妈在海边」「去年和小明的视频」；支持合并、移走认错的人脸、隐藏路人。默认关闭，手动开启后才运行，数据可一键清除。
- **离线中文地址**：由照片 GPS 得出省 / 市 / 区县 / 乡镇 / 附近村庄（中国含港澳台、加拿大，按真实行政边界），可搜「江苏丹阳」；按地区、时间、文件夹统计，并导出 Excel。不联网、不改照片。
- **多格式与相机 RAW**：JPG / PNG / HEIC / TIFF / WebP / AVIF，以及 NEF、CR3、CR2、RAF、DNG、ARW 等相机底片。
- **独立窗口与后台驻留**：桌面版使用独立窗口，关闭窗口只会收到系统托盘，索引和手机访问继续运行。
- **屏幕截图自动隔离与文字搜索**：截图、屏幕翻拍与文档单独存放，不影响生活照检索；内置本地 OCR，可搜索图片里的文字（源码环境需安装 `.[ocr]`）。
- **私有手机远程与自动入库**：默认仅监听 `127.0.0.1`；可显式开启 `--host` + `--password` 配合 Tailscale 加密直连（支持 HTTP `Range` 视频拖动播放）、后台定时自动增量索引及手机浏览器一键导入。
- **大库安全与低内存检索**：递归扫描目录、任务暂停/继续/断点续建、同盘移动/改名保留向量、大批量防误删保护、NumPy 内存映射向量检索（10 万级预热 P95 约 133 ms）与 SQLite 完整性校验备份。

## 快速开始

### 方式一：Windows 安装包（推荐普通用户）

1. 前往 [Releases](https://github.com/yuanqingfei/meadiaKing/releases/latest) 下载 **`MediaKing-0.85-win-x64-setup.exe`**（无需管理员权限、无需安装 Python 或联网下载模型）。
   - 已内置无损 FP16 权重 / FP32 推理的 Chinese-CLIP ONNX 模型（与原 PyTorch FP32 余弦相似度 `0.9999997+`）、离线地名库与 FFmpeg。
2. 安装后双击 **MediaKing**（首次未签名提示 SmartScreen 时选「更多信息 → 仍要运行」），会打开独立应用窗口。
3. 在右上角 **「相册与索引」** 中填写本机照片目录，开始建立索引。

### 方式二：源码 / Python 虚拟环境（开发者与自定义部署）

```bash
python -m venv .venv
.venv/bin/pip install -e .             # Windows 用 .venv\Scripts\pip；可选附加 .[ocr] / .[onnx] / .[dev]
mediaking serve --open                 # 默认 http://127.0.0.1:8765
```

Windows PowerShell 开启局域网 / Tailscale 手机访问 + 后台自动增量索引（完整推荐示例）：

```powershell
.\.venv\Scripts\mediaking.exe --db "$env:MEDIAKING_HOME\index.db" serve --host 0.0.0.0 --port 8765 --password "你的口令" --auto-index-minutes 15 --open
```

> `--db` 是全局参数，必须写在 `serve` **前面**（默认 `$env:MEDIAKING_HOME\index.db`，未设置时为 `~\.mediaking\index.db`）；其余参数写在 `serve` **后面**（`--port` 默认 `8765`）。详细参数表与 Tailscale / Syncthing 配置见 **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**。

常用命令行速查：

```bash
mediaking index ~/Pictures                                  # 增量索引（递归照片/视频/音频）
mediaking search "三年前在杭州吃火锅的照片" --html out/s.html
mediaking search-text "发票 12345"                          # OCR 图片文字搜索（需 .[ocr]）
mediaking memories --html out/memories.html                 # 事件 / 旅行 / 年度故事
mediaking recap --year 2024 -o out/recap_2024.mp4           # 年度回忆视频
mediaking backup "library-backup.db"                        # 完整性校验快照备份（restore 恢复）
```

> 没有现成素材？可运行 `pip install piexif && python scripts/make_demo_library.py demo_library` 生成演示相册。

### Windows 索引加速（试用分支）

新构建的 Windows x64 试用包默认启用 DirectML。已发布的旧安装包不含此改动。打开「相册与索引」可查看当前计算设备、关闭或重新开启显卡，修改从下一批生效。开关按索引库保存。首次检测和每 32 批抽一张与 CPU 对比。显卡初始化或运行失败、向量异常或抽样余弦相似度低于 0.9999 时，当前批用 CPU 重算，本轮后续使用 CPU。原有 ONNX 同模型同精度索引可继续增量更新。更换模型或量化精度仍需单独建库。

- 仅照片与视频帧的图像向量使用 DirectML。文本搜索、人物识别和 OCR 沿用原路径。显卡首次启动可能较慢。
- 边推理边预读下一批照片或下一个视频。长视频按时间段选取关键帧，时间戳或覆盖不足时退回原来的定时抽帧。
- 源码版需选择 ONNX 后端及 FP16 或 FP32 模型。请使用独立虚拟环境，避免同时安装 `onnxruntime` 与 `onnxruntime-directml`。PyTorch 后端不使用这个 DirectML 开关。

## 查询能力一览

| 维度 | 示例 | 实现 |
| --- | --- | --- |
| 相对时间 | 三年前 / 去年 / 前年 / 上个月 / 最近7天 / 昨天 | 规则解析 |
| 绝对时间 | 2023年5月 / 2024 / 2023-05 / 2014年5月24日 | 规则解析（含日粒度） |
| 节日 | 春节 / 中秋（农历表）/ 国庆 / 五一 / 元旦 / 圣诞 | 节日日期窗口 |
| 季节 / 时段 | 夏天 / 寒假 / 晚上 / 周末 | 月份、小时、星期过滤 |
| 地点 | 江苏丹阳 / 西湖区 / 吕城镇 / Sanya | 离线行政边界（中国至村镇，加拿大至社区）；其他国家为 GeoNames 最近城镇 |
| 类型 | 照片 / 视频 / 音频 | EXIF / 文件类型 |
| 人物 | 妈妈 / 我和小明 | 本地人脸分组 + 你起的名字 |
| 画面内容 | 吃火锅 / 冰雕 / 海边 / 熊猫 | Chinese-CLIP 图文向量（视频按帧定位最佳时间点） |

## 架构概览

```text
            ┌──────────── index（一次性 / 增量，后台） ────────────┐
 照片/视频 ─►│ EXIF/ffprobe: 时间·GPS │ 离线逆地理编码 │ CLIP 向量(视频抽帧) │─► SQLite (单文件)
            └──────────────────────────────────────────────────────┘
                                                                     │
  "三年前在杭州吃火锅" ─► 查询解析(时间/地点/类型/内容) ─► 结构化过滤 ─► 向量排序 ─► 结果
                                                                     │
                              memories：事件切分 → CLIP 零样本打标签 → 封面挑选/连拍去重
                                        → 推断常住地 → 旅行 → 年度故事 / 那年今日 → 回忆视频
```

| 模块 | 职责 |
| --- | --- |
| [`metadata.py`](mediaking/metadata.py) | EXIF（含 HEIC）、视频/音频元数据探测与内置 FFmpeg 自动发现 |
| [`geo.py`](mediaking/geo.py) | GeoNames cities15000 离线地名库与中文逆地理编码 |
| [`places.py`](mediaking/places.py) / [`place_report.py`](mediaking/place_report.py) | 离线行政区划查询、照片自带地址、地点统计与 Excel 导出 |
| [`embed.py`](mediaking/embed.py) / [`embed_onnx.py`](mediaking/embed_onnx.py) / [`clip_processor.py`](mediaking/clip_processor.py) | 本地 PyTorch / ONNX Runtime（无损 FP16 权重）推理与纯 Python 预处理 |
| [`indexer.py`](mediaking/indexer.py) | 递归增量索引、视频抽帧、移动/改名识别与防误删保护 |
| [`screen.py`](mediaking/screen.py) / [`ocr.py`](mediaking/ocr.py) | 屏幕/文档零样本隔离与可选 RapidOCR 文字索引 |
| [`query.py`](mediaking/query.py) / [`search.py`](mediaking/search.py) | 自然语言解析、过滤、内存映射向量排序、低相关度提示与连拍折叠 |
| [`faces.py`](mediaking/faces.py) / [`people.py`](mediaking/people.py) | 本地人脸检测与特征（YuNet + SFace，ONNX Runtime）、人物分组、命名与更正 |
| [`memories.py`](mediaking/memories.py) / [`recap.py`](mediaking/recap.py) | 事件/旅行/年度故事与年度回忆视频生成 |
| [`engine.py`](mediaking/engine.py) / [`service.py`](mediaking/service.py) / [`server.py`](mediaking/server.py) | 模块化单体：引擎门面、JSON 服务接口与安全 HTTP 适配器 |
| [`desktop.py`](mediaking/desktop.py) / [`web/`](mediaking/web/) | 桌面启动器（支持命令行透传）与无外部依赖的本地 Web 界面 |

## 构建桌面安装包与更多文档

在 Windows 目标机上导出模型并构建精简安装包（需 Inno Setup 6，自动化工作流见 [.github/workflows/build-desktop.yml](.github/workflows/build-desktop.yml)）：

```powershell
python scripts/export_onnx.py --outdir build_assets/models/onnx --no-quantize --drop-fp32
python scripts/build_desktop.py --backend onnx --onnx-variant fp16 --installer --no-zip
```

- **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)** — 安装启动、参数详解、手机远程访问、数据备份与常见问题
- **[docs/LARGE_LIBRARY.md](docs/LARGE_LIBRARY.md)** — 10 万至 100 万规模检索性能、断点恢复与长稳测试记录
- **[docs/ROADMAP.md](docs/ROADMAP.md)** — 已完成的内容、下一步计划与不做的事
- **[docs/EVALUATION.md](docs/EVALUATION.md)** — 同类项目对比，以及模型、屏幕过滤、OCR、人脸、地址的评测记录

## 数据来源

行政区划与村镇名：© OpenStreetMap contributors, Overture Maps Foundation，[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)（衍生数据文件 [`places_cn.bin`](mediaking/geodata/places_cn.bin)、[`places_ca.bin`](mediaking/geodata/places_ca.bin) 同样采用 ODbL，可用 [`scripts/geo`](scripts/geo) 重新生成）。其他地区城镇：[GeoNames](https://www.geonames.org/)，CC BY 4.0。
