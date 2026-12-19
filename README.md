# MediaKing · 本地私有的照片/视频 AI 搜索与回忆整理

> 一句话找到 “三年前在杭州吃火锅的照片”，并自动把相册整理成 **事件 → 旅行 → 年度故事 → 年度回忆视频**。
> **全部在本机运行**：不上传任何照片、不调用任何云端 API（模型和离线地名库首次下载后即可断网使用）。

## 快速开始

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # 需要 ffmpeg 处理视频：apt install ffmpeg / brew install ffmpeg

mediaking index ~/Pictures        # 增量索引（只处理新增/修改的文件，删除的会自动清理）
mediaking search "三年前在杭州吃火锅的照片"
mediaking search                  # 交互模式，模型常驻，连续查询
mediaking search "去年夏天在海边的视频" --html out/search.html
mediaking memories --html out/memories.html     # 事件 / 旅行 / 年度故事 / 那年今日
mediaking recap --year 2024 -o out/recap_2024.mp4   # 年度回忆视频
```

没有现成素材？生成一个演示相册（Wikimedia Commons 图片 + 伪造的 EXIF 时间/GPS，横跨 2023–2026 年多次旅行）：

```bash
pip install piexif
python scripts/make_demo_library.py demo_library
```

## 查询能力

| 维度 | 示例 | 实现 |
|---|---|---|
| 相对时间 | 三年前 / 去年 / 前年 / 上个月 / 最近7天 / 3 years ago | 规则解析 |
| 绝对时间 | 2023年5月 / 2024 / 2023-05 | 规则解析 |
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
| [`metadata.py`](mediaking/metadata.py) | EXIF（含 HEIC）、视频 QuickTime/ISO6709 位置与时间 |
| [`geo.py`](mediaking/geo.py) | GeoNames cities15000 离线地名库，中文名解析，偏向大城市的逆地理编码 |
| [`embed.py`](mediaking/embed.py) | 本地 CLIP（自动选择 CUDA / Apple MPS / CPU） |
| [`indexer.py`](mediaking/indexer.py) | 增量索引、视频抽帧 |
| [`query.py`](mediaking/query.py) | 中文/英文自然语言 → 结构化查询 |
| [`search.py`](mediaking/search.py) | 过滤 + 语义排序（自适应阈值） |
| [`memories.py`](mediaking/memories.py) | 事件、旅行、年度故事、那年今日 |
| [`recap.py`](mediaking/recap.py) | 年度回忆视频（标题卡 / Ken Burns / 转场） |
| [`report.py`](mediaking/report.py) | 自包含 HTML 报告 |

## 原型的局限 & 下一步

- **移动端**：目前是桌面 Python 原型。上手机可将 Chinese-CLIP 导出为 Core ML / TFLite（图像塔约 85M 参数，可量化到 INT8），在充电时后台建索引。
- **查询理解**：规则解析器零延迟、可解释；可再加一个端侧小 LLM（1–3B）处理更口语化的说法，输出相同的 `Query` 结构。
- **人物**：加入本地人脸聚类与命名（“和妈妈在一起的照片”），这也是家谱/家族时间线的基础。
- **回忆视频**：加入视频片段剪辑、节拍对齐的背景音乐、AI 生成的标题与旁白（端侧小模型）。
- **地标/细粒度地点**：“西湖边”目前依靠语义匹配，可加入 POI 离线库。
