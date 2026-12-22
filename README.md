# MediaKing · 本地私有的照片/视频 AI 搜索与回忆整理

> 当前版本：**0.5**（Windows x64 精简安装包已发布 · 详见 **[完整使用说明（docs/USER_GUIDE.md）](docs/USER_GUIDE.md)**）
> 一句话找到 “三年前在杭州吃火锅的照片”，并自动把相册整理成 **事件 → 旅行 → 年度故事 → 年度回忆视频**。
> **全部在本机运行**：不上传任何照片、不调用任何云端 API（内置模型和离线地名库后即可断网使用）。

## 快速开始

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # 视频用随依赖安装的 imageio-ffmpeg；系统 ffmpeg/ffprobe 会自动优先使用

mediaking serve --open            # 本地 Web 应用：在页面里添加文件夹、建索引、搜索
mediaking index ~/Pictures        # 增量索引（只处理新增/修改的文件，删除的会自动清理）
mediaking search "三年前在杭州吃火锅的照片"
mediaking search                  # 交互模式，模型常驻，连续查询
mediaking search "去年夏天在海边的视频" --html out/search.html
mediaking memories --html out/memories.html     # 事件 / 旅行 / 年度故事 / 那年今日
mediaking recap --year 2024 -o out/recap_2024.mp4   # 年度回忆视频
```

### 本地 Web 应用（推荐入口）

```bash
mediaking serve --open                       # 默认 http://127.0.0.1:8765
mediaking --db ~/Pictures/mediaking.db serve --port 8765
```

页面右上角「相册与索引」里填写本机照片文件夹即可建立**全量索引**；再次点击只处理新增/变更
（**增量更新**），任务在后台线程运行并显示进度。索引完成后直接在搜索框问
「三年前在杭州吃火锅的照片」；点击结果卡片会在页面内打开大图/视频查看层，可用两侧按钮或
`←` / `→` 键切换其他结果，`Esc` 关闭，也可从查看层打开原文件。
Web 服务默认只绑定 `127.0.0.1`，不开放局域网或公网，照片、缩略图与索引都不会离开本机。

#### 手机远程访问（局域网 / Tailscale）与自动增量索引

需要用手机浏览器查阅家里电脑上的相册时，可显式开启监听并设置访问口令（非本机绑定默认强制要求口令；支持 HTTP `Range` 视频拖动播放）：

```bash
mediaking serve --host 0.0.0.0 --password "你的口令" --auto-index-minutes 15
```

Windows PowerShell（显式指定数据库和端口，推荐示例）：

```powershell
.\.venv\Scripts\mediaking.exe --db "$env:MEDIAKING_HOME\index.db" serve --host 0.0.0.0 --port 8765 --password "你的口令" --auto-index-minutes 15 --open
```

- **参数位置与默认值**：`--db` 是全局参数，必须写在 `serve` **前面**（默认 `$env:MEDIAKING_HOME\index.db`，未设置时为 `~\.mediaking\index.db`）；其余参数写在 `serve` **后面**（`--port` 默认 `8765`）。完整说明见 [docs/USER_GUIDE.md](docs/USER_GUIDE.md)。
- **外网访问**：推荐在电脑和手机安装 Tailscale（个人免费，点对点加密直连），手机浏览器访问 `http://<电脑的Tailscale地址>:8765` 输入口令即可。
- **新拍照片自动入库**：手机上可用 **Syncthing** 加密同步（保留 EXIF 拍摄时间与 GPS）到电脑相册子目录，打开「相册与索引 → 后台自动增量索引」即可定时巡检新文件（默认跳过 5 秒内仍在写入的文件）；也可以直接点页面右上角 **「上传媒体」** 从手机浏览器上传到 `<相册根目录>/手机上传` 并自动触发增量索引。
- **免口令（不推荐）**：仅在完全可信的隔离私有网络下可加 `--allow-no-auth`。对应环境变量：`MEDIAKING_HOST`、`MEDIAKING_PASSWORD`、`MEDIAKING_AUTO_INDEX_MINUTES`。

当前 Web 支持相册概览、可暂停的索引队列、自动增量索引、手机上传、独立 OCR 任务、自然语言搜索、分页/连拍折叠、结果灯箱浏览和图片文字搜索。
`memories` / `recap` 仍在 Engine 层，下一阶段接入同一个界面。

索引时会自动排除**屏幕/文档照片**：复用同一份 CLIP 图片向量做零样本判别（[`screen.py`](mediaking/screen.py)），
命中的照片只保留元数据、不写向量，不进入搜索、回忆事件、封面和年度视频，页面会显示“已自动排除 N 张”。
该规则在 177 张真实相册上校准（38/38 张屏幕翻拍全部召回；会议投影也会被排除）。阈值可用
`MEDIAKING_SCREEN_MEAN` / `MEDIAKING_SCREEN_MAX` 调整。旧数据库下次运行 `index` 时会用已存向量自动回填分类，
无需重新跑图像模型。OCR 文本搜索见下文（可选安装 `[ocr]`）。

视频无需单独安装 ffmpeg：`imageio-ffmpeg` 自带一份静态 ffmpeg。装了系统 `ffmpeg`/`ffprobe` 会优先使用；
也可以用 `MEDIAKING_FFMPEG` / `MEDIAKING_FFPROBE` 指定路径。缺少 ffprobe 时会回退解析 `ffmpeg -i` 的
时长、拍摄时间和 GPS；索引面板会在开始前显示视频支持是否就绪。

### 递归扫描与音频

索引时给**一个根目录**即可：`iter_media` 用 `os.walk` 递归扫描所有子目录（跳过以 `.` 开头的隐藏目录/文件），
不再需要一个一个子文件夹指定。会纳入：

- 图片（`.jpg/.jpeg/.png/.heic/.heif/.webp/.bmp/.tif/.tiff`）；
- 视频（`.mp4/.mov/.m4v/.avi/.mkv/.3gp/.webm`）；
- 音频（`.mp3/.m4a/.aac/.wav/.flac/.ogg/.oga/.opus/.wma/.aif/.aiff/.amr`）。

音频走轻量元数据索引，不跑 CLIP 或 OCR：读取时长、拍摄/创建时间（缺失时回退文件时间）、标题、艺人和专辑标签。
可以用「音频」「录音」「音乐」等类型词，或 `2024年的录音` 这样的时间过滤来找；带内容词时按文件名/标题/艺人/专辑
做子串匹配（例如「会议录音」→ 文件名含“会议”的音频）。Web 用 ♪ 卡片显示音频，点击后在灯箱内直接播放。
**音频不会做语音转文字**：目前不能按语音内容做语义搜索；如果需要，下一步应接入本地 ASR。

语义搜索默认返回完整的 top-K 排序，不再用隐藏的 `top1 - 0.06` 截断结果。Top1 相似度低于校准值
（`MEDIAKING_LOW_CONFIDENCE`，默认 0.42）时，CLI 和 Web 会显示**低置信度警告**，但仍展示结果；
需要硬阈值时可显式传 `--min-score`。该阈值只在 177 张真实相册上校准，是警告信号，不是可靠的“无答案”判断。

架构是**模块化单体**：`Engine`（索引、检索、模型）← `Service`（JSON API、后台任务）← `HTTP/Web UI`。
三层在同一个进程里直接调用；现有 CLI 仍直接使用同一套底层组件。将来需要多端时，只需把同一套
Service 接口装进本机常驻的 Hub 服务，手机作为薄客户端连接，不需要重写索引和检索。

没有现成素材？生成一个演示相册（Wikimedia Commons 图片 + 伪造的 EXIF 时间/GPS，横跨 2023–2026 年多次旅行）：

```bash
pip install piexif
python scripts/make_demo_library.py demo_library
```

## 查询能力

| 维度 | 示例 | 实现 |
|---|---|---|
| 相对时间 | 三年前 / 去年 / 前年 / 上个月 / 最近7天 / 3 years ago | 规则解析 |
| 绝对时间 | 2023年5月 / 2024 / 2023-05 / 2014年5月24日 / 2014-05-24 | 规则解析（含日粒度） |
| 节日 | 春节 / 中秋（农历表）/ 国庆 / 五一 / 元旦 / 圣诞 | 节日日期窗口 |
| 季节/时段 | 夏天 / 寒假 / 晚上 / 周末 | 月份、小时、星期过滤 |
| 地点 | 杭州 / 成都 / Sanya | GeoNames 离线地名库（含中文别名）+ 距离半径匹配 |
| 类型 | 照片 / 视频 | EXIF / 文件类型 |
| 内容 | 吃火锅 / 冰雕 / 海边 / 熊猫 | Chinese-CLIP 图文向量，视频按帧检索并返回最佳时间点 |

演示相册上的真实输出（`--now 2026-12-19`）：

```
### 三年前在杭州吃火锅的照片
解析: 三年前 → 2023年 | 类型: 照片 | 地点: 杭州 (杭州, CN) | 内容: 吃火锅
  0.441  2023-05-01 19:20  杭州   photo  IMG_20230501_192000.jpg
  0.433  2023-05-01 19:45  杭州   photo  IMG_20230501_194500.jpg     ← 2026 年成都的火锅被正确排除
### 前年冬天哈尔滨的冰雕
解析: 前年 → 2024年 | 季节: 冬天 | 地点: 哈尔滨 (哈尔滨, CN) | 内容: 冰雕
  0.460  2024-01-20 19:30  哈尔滨  video  VID_20240120_ice.mp4 @0s
  0.456  2024-01-20 18:30  哈尔滨  photo  IMG_20240120_183000.jpg
```

## 架构

```
            ┌──────────── index（一次性 / 增量，后台） ────────────┐
 照片/视频 ─►│ EXIF/ffprobe: 时间·GPS │ 离线逆地理编码 │ CLIP 向量(视频抽帧) │─► SQLite (单文件)
            └──────────────────────────────────────────────────────┘
                                                                     │
 "三年前在杭州吃火锅" ─► 查询解析(时间/地点/类型/内容) ─► 结构化过滤 ─► 向量排序 ─► 结果
                                                                     │
                              memories：事件切分 → CLIP 零样本打标签 → 封面挑选/连拍去重
                                        → 推断常住地 → 旅行 → 年度故事 / 那年今日 → 回忆视频
```

| 模块 | 说明 |
|---|---|
| [`metadata.py`](mediaking/metadata.py) | EXIF（含 HEIC）、视频 ffprobe/ffmpeg 元数据、内置 ffmpeg 自动发现 |
| [`geo.py`](mediaking/geo.py) | GeoNames cities15000 离线地名库，中文名解析，偏向大城市的逆地理编码 |
| [`embed.py`](mediaking/embed.py) | 本地 CLIP（自动选择 CUDA / Apple MPS / CPU） |
| [`indexer.py`](mediaking/indexer.py) | 增量索引、视频抽帧 |
| [`query.py`](mediaking/query.py) | 中文/英文自然语言 → 结构化查询 |
| [`search.py`](mediaking/search.py) | 过滤 + 语义排序 + 低置信度提示（默认不隐藏结果） |
| [`screen.py`](mediaking/screen.py) | 零样本屏幕/文档识别，索引时排除无关截图 |
| [`memories.py`](mediaking/memories.py) | 事件、旅行、年度故事、那年今日 |
| [`recap.py`](mediaking/recap.py) | 年度回忆视频（标题卡 / Ken Burns / 转场） |
| [`report.py`](mediaking/report.py) | 自包含 HTML 报告 |
| [`engine.py`](mediaking/engine.py) | Engine 门面：缓存 Library、索引/增量更新、统计、后台任务进度事件 |
| [`service.py`](mediaking/service.py) | Service JSON 接口：搜索、统计、索引任务状态（无 HTTP 依赖） |
| [`server.py`](mediaking/server.py) | 本地 HTTP 适配器：回环地址限制、CSP、缩略图/原图、静态 Web UI |
| [`web/`](mediaking/web/) | 无外部依赖的本地 Web 界面（HTML/CSS/JS） |

## 分发与桌面安装包（Windows x64 精简版）

v0.5 起 Windows 安装包默认采用 **ONNX Runtime + 无损 FP16 权重存储 / FP32 推理 + 纯 Python 预处理**（移除打包中的 `torch` / `transformers` 等重型依赖），在保持与 PyTorch FP32 向量一致性 ≈ `0.9999997`、屏幕过滤阈值完全不变的前提下，大幅缩减安装包体积。

在目标系统上构建（PyInstaller 不能交叉编译）：

```powershell
# 1) 导出无损 FP16 权重 ONNX 模型（可在独立的导出环境中运行）
python scripts/export_onnx.py --outdir build_assets/models/onnx --no-quantize --drop-fp32

# 2) 在不含 torch/transformers 的精简环境中构建 Windows 安装包（需 Inno Setup 6）
python scripts/build_desktop.py --backend onnx --onnx-variant fp16 --installer --no-zip
```

主要输出：

- Windows x64 安装包：`dist/MediaKing-0.5-win-x64-setup.exe`（用户态安装，无需管理员权限，自动创建开始菜单/可选桌面快捷方式）；
- 便携版 zip：去掉 `--no-zip` 可同时生成 `dist/MediaKing-win-x64.zip`；
- 传统 PyTorch 版 / Intel Mac：`--backend torch` 保留兼容（Mac Intel 需使用 [macos-intel.txt](packaging/constraints/macos-intel.txt)）。

用户不需要装 Python、ffmpeg 或联网下载模型。窗口版启动器 [desktop.py](mediaking/desktop.py) 会：
优先绑定 `127.0.0.1:8765`（占用时自动切换空闲端口）、打开默认浏览器、把索引放在系统用户数据目录
（Windows `%LOCALAPPDATA%\MediaKing`），日志写入同目录的 `mediaking.log`。带参数运行
（例如 `MediaKing.exe serve --host 0.0.0.0 --password ...`）会直接透传给命令行入口。
页面右上角的「退出」会停止本地服务。

GitHub Actions 工作流在 [.github/workflows/build-desktop.yml](.github/workflows/build-desktop.yml)（模板同步保存在
`packaging/build-desktop.workflow.yml`）：推送 `v*` tag 或手动触发时会构建精简 Windows 安装包、验证 FP16 ONNX 与
PyTorch FP32 的向量一致性、运行离线端到端冒烟测试并上传到 GitHub Release。未签名的安装包在 Windows 首次运行会弹
SmartScreen（「更多信息 → 仍要运行」）。

## 路线图 & ONNX Runtime 推理（可选）

对标 GitHub 项目的调研与优先级见 [docs/ROADMAP.md](docs/ROADMAP.md)（Immich 的 OCR/混合筛选、
LibrePhotos 的 ONNX Runtime + 按需模型、digiKam 的挑片/去重等）。

当前在落地 **ONNX Runtime 后端**，作为可选加速/瘦身路径（默认仍是 PyTorch）：

```bash
pip install -e ".[onnx]"
python scripts/export_onnx.py                  # 生成 image_fp32 + text_fp32 + int8 模型
$env:MEDIAKING_BACKEND = "onnx"                # 或 MEDIAKING_BACKEND=onnx
$env:MEDIAKING_ONNX_VARIANT = "fp32"           # ONNX 默认就是 fp32；int8 仍为实验项
mediaking --db new.db index <folder>           # ONNX 建议用新库重建索引
```

模型目录默认 `~/.mediaking/models/onnx`，可用 `MEDIAKING_ONNX_DIR` 修改。切换后端后必须重建向量索引。

**大库首轮索引**：默认批量已从 16 调到 32；如果已导出 ONNX fp32 模型，可再设上面两个 ONNX
环境变量。第一次跑大库时还可以临时设置 `MEDIAKING_AUTO_OCR=0`，跳过屏幕/文档照片的自动 OCR
（否则几千张截图会额外耗时数小时）；之后去掉这个变量再运行一次 `index`，只会补 OCR，不会重嵌照片。

### OCR：搜索屏幕/文档照片里的文字

屏幕/文档照片不进入普通照片搜索，但可以用本机 RapidOCR 识别文字，作为独立的“图片文字”索引：

```bash
pip install -e ".[ocr]"
mediaking --db <db> index <相册目录>          # 新分类的屏幕照片会自动 OCR；旧库会补齐
mediaking --db <db> search-text "发票 12345"   # 多个词是 AND；CLI 不需要加载视觉模型
```

Web 搜索框右侧勾选「也搜图片文字」会显示单独的 OCR 结果区（片段 + 缩略图），不会把截图混进
普通照片结果。OCR 仅对 `is_screen=1` 的媒体运行，置信度低于 `MEDIAKING_OCR_MIN_SCORE`（默认 0.5）
的文本行会被丢弃；未安装 `rapidocr` 时索引照常工作，只是没有文字搜索。图片文件不被上传，
识别文本保存在本机 `ocr_text` 表。查询默认是多词 AND 的精确子串；若没有精确命中，会用字符
bigram 覆盖度做模糊兜底（例如 OCR 漏掉“统一发票”的“一”仍能找到），结果会标注“近似匹配”。
OCR 查询会经过和照片搜索相同的 `parse_query`：时间/地点/类型限制同样生效；自然语言内容词会
用 jieba search 模式分词；精确查找失败时做 OR 兜底，但要求去掉“截图/扫描件”等意图词和单字碎词后
至少 60% 的内容字符被命中，避免零散字词带来误报（`.[ocr]` 已包含 jieba）。
只给“2017年的照片”这类过滤条件、没有内容词时，也会列出符合条件的 OCR 结果。

## 原型的局限 & 下一步

- **移动端**：目前是桌面 Python 原型。上手机可将 Chinese-CLIP 导出为 Core ML / TFLite（图像塔约 85M 参数，可量化到 INT8），在充电时后台建索引。
- **查询理解**：规则解析器零延迟、可解释；可再加一个端侧小 LLM（1–3B）处理更口语化的说法，输出相同的 `Query` 结构。
- **人物**：加入本地人脸聚类与命名（“和妈妈在一起的照片”），这也是家谱/家族时间线的基础。
- **回忆视频**：加入视频片段剪辑、节拍对齐的背景音乐、AI 生成的标题与旁白（端侧小模型）。
- **地标/细粒度地点**：“西湖边”目前依靠语义匹配，可加入 POI 离线库。


## 索引保护与恢复

建议首次大批量导入前备份已有索引。以下命令从默认数据库创建快照，恢复到新库，再用新库核对统计信息。自定义源库时，在 `backup` 前加 `--db 原库路径`。

```powershell
python -m mediaking backup "library-backup.db"
python -m mediaking --db "library-restored.db" restore "library-backup.db"
python -m mediaking --db "library-restored.db" stats
python -m mediaking --db "library-restored.db" serve
```

- 备份包含索引、向量、OCR 文本及库内设置，不含原媒体文件和模型。备份与恢复均校验 SQLite 完整性、外键和必要表列，目标必须是新文件。恢复后按需用 `--db` 指向新库。快照包含本地文件路径和识别文字，请妥善保存。
- 目录遍历或文件状态读取报错时，保留该扫描根目录的旧记录。若一次缺失至少 100 条，或缺失至少 5 条且占该目录旧记录的 20% 以上，默认暂停清理。检查 `scan_errors` 和 `protected` 计数，先确保磁盘、网络和权限正常。
- 确认文件确已移除且有备份后，可运行 `python -m mediaking index "D:\Photos" --allow-large-prune`。此选项只放宽数量限制，扫描错误仍会阻止清理。清理只影响索引。
- 音视频元数据探测每次最多 30 秒，视频抽帧每次最多 120 秒。照片或视频帧推理失败时逐次减半重试。单文件失败会跳过并打印原因，下次索引可重试。数据库写入错误会中止任务并回滚当前事务，保留已提交的批次。


## 大库任务与资源使用

在桌面或 Web 的「相册与索引」中添加文件夹。已有任务时可继续加入其他目录，同一组目录的未完成请求会合并。任务串行执行，暂停当前任务后，下一项可以开始。每个索引库请只运行一个服务实例。

- **暂停、继续、取消** 在文件或批次边界生效。正在运行的推理、视频抽帧或 OCR 可能需要等待。取消会保留已经提交的数据。继续会重新扫描目录，跳过未变化的已提交文件，未提交的部分会重新处理。进度数字按本轮扫描计算。
- **重启** 会载入数据库旁的 `<数据库文件名>.jobs.json`。中断的任务显示为已暂停，确认目录可用后点「继续」。排队中的任务会自动启动。队列文件保存本地路径、进度和最近 20 个结束任务，与 SQLite 备份分开保存。恢复到新库后请重新添加所需任务。
- **文字识别** 在基础索引完成后单独排队，默认自动补录屏幕和文档图片。也可以设置 `MEDIAKING_AUTO_OCR=0` 禁止自动排队，再点「补录图片文字」。依赖 `.[ocr]`，手动任务只处理尚无 OCR 记录的图片。命令行 `index` 仍按环境变量在前台执行。
- **移动与改名** 通过同一文件系统的文件标识、大小和纳秒修改时间匹配，旧路径消失且唯一匹配时保留原 ID、向量和文字。升级旧库后先在原位置做一次增量更新以记录文件标识。跨盘、硬链接、缺少稳定文件标识或旧记录已清理时可能需要重新计算。跨扫描根目录移动时先更新目标目录。
- **内存与磁盘** 搜索首次加载时从 SQLite 分批写入系统临时目录，使用只读 NumPy 内存映射，每批最多计算 16,384 个向量的相似度。每个搜索快照约需「向量条数 × 维数 × 4 字节」临时空间，进程释放映射后由系统回收。元数据、文件路径和部分查询结果仍占用内存。没有更改原始向量精度。

## 大库性能与验收

[第三阶段测试条件、实测数据和复现命令](docs/LARGE_LIBRARY.md)。任务面板显示服务内存、峰值和当前阶段的平均处理速度。升级源码环境时请同步安装新增依赖 `psutil>=5.9`。
