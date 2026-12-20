# MediaKing 路线图（2026-12-20）

版本号保持在 **0.5**。当前阶段不继续打包/发布，先把搜索质量、索引噪声和推理基础设施做扎实；
GitHub 上原来的 v0.5 Release 已撤回草稿，等成熟后再用同一个版本号覆盖发布。

## 调研：GitHub 上相近的项目

star 数/活跃度取自 2026-12-20 的 GitHub API；许可证以仓库为准，直接复用代码前需要再核对。

| 项目 | 规模/许可 | 特点 | 对 MediaKing 的价值 |
|---|---|---|---|
| [Immich](https://github.com/immich-app/immich) | ~122k★，AGPL-3.0 | 自托管相册平台；[搜索](https://docs.immich.app/features/searching/) = CLIP + 人脸 + **OCR 文字** + 地点/标签/相机/时间/路径过滤；CLIP 模型可切换，有按语言的召回/延迟/内存基准 | 学“混合检索 + 多语言模型基准”；不学 Postgres/VectorChord 的服务端复杂度 |
| [LibrePhotos](https://github.com/LibrePhotos/librephotos) | ~8.2k★，MIT | 自托管；[1.2.0](https://docs.librephotos.com/de/blog/1-2-0/) 把所有 ML 迁到 **ONNX Runtime**、移除 PyTorch/transformers；Windows 独立版（SQLite 放 LOCALAPPDATA、托盘退出、模型首扫下载）；Memories 页面；详细公开了扫描优化 | 最直接可借鉴：ONNX 推理、按需模型、单机桌面形态、Memories 交互、扫描性能 |
| [PhotoPrism](https://github.com/photoprism/photoprism) | ~41k★，许可证字段需核对 | 标签/人脸/地点/质量等组合过滤；ONNX 人脸；可接 Ollama/OpenAI 做 caption | 学“AI 标签 + 确定性过滤”的组合和可选 caption |
| [digiKam](https://www.digikam.org/about/features/) | 桌面老牌项目，2026 仍在发版 | AI 模型可选下载、纯本地；人脸、自动标签、**美学评分/挑片**、相似图/去重、自然语言高级搜索 | 学桌面产品的可纠正性、质量挑片、按需模型管理 |
| [MaterialSearch](https://github.com/chn-lee-yumi/MaterialSearch) | ~2k★，GPL-3.0 | 中文素材语义搜索：Chinese-CLIP、文搜图/图搜图/文搜视频片段/最佳帧、Windows 整合包 | 证明 Chinese-CLIP 的中文效果；参考视频片段定位与中文打包体验 |
| [FrankSherlock](https://github.com/akitaonrails/FrankSherlock) | ~314★，Rust，GPL-3.0 | 本地视觉模型描述 + OCR + 缩略图 + SQLite；dHash + 文本 Jaccard + 并查集做近重复 | 学 OCR/caption、近重复分组（记忆选片去重） |
| [LiveRecall](https://github.com/VedankPurohit/LiveRecall) | ~167★，MIT | 本地截图 OCR + 语义搜索 + 加密 | 把“截图/文档文字搜索”做成独立轨道 |
| [facet](https://github.com/ncoevoet/facet) | ~459★，Python | 本地评分/挑片/人脸/语义搜索 | 质量评分与 culling 的 UI/功能参考 |
| [HomeGallery](https://github.com/xemle/home-gallery) | ~1.2k★ | 自托管相册；部分 AI 依赖其公共 API | **不学**依赖公共 API 的部分（违背纯本地） |

### 关键事实

- LibrePhotos 1.2 的 ONNX 迁移证明：去掉 PyTorch/transformers 能显著减小发布体积、加快构建；
  他们的 Windows 独立版（SQLite + 托盘 + 模型首扫下载）也验证了我们的单机桌面路线。
- Immich 的模型基准表显示：不同/多语言 CLIP 模型在中文、内存、速度上差异很大，不应凭感觉选模型；
  中文搜索并非“难”，而是模型与检索层要选对。
- digiKam/LibrePhotos 的选片、去重、人脸纠正都说明：**可纠正的交互**比再堆一个自动模型更有价值。
- 我们自己的 177 张真实相册基线：CLIP 单向量对简单语义查询有效，但细粒度/组合语义差；
  屏幕/文档翻拍占 21.5%，会污染搜索、事件标签与年度视频。屏幕过滤已实现（见 `screen.py`）。

## 决定做什么、不做什么

### 现在做（P0）

1. **ONNX Runtime 推理后端（当前进行中）**
   - 导出 Chinese-CLIP 的 image tower / text tower 为 ONNX（fp32），再动态量化 INT8；
   - 同一台机器、同一 177 张标注集上验证：向量余弦、检索指标（P@10 / R@20 / nDCG@10）、
     单张耗时、模型体积；
   - `mediaking.embed.get_embedder` 增加 opt-in 后端（`MEDIAKING_BACKEND=onnx`），PyTorch 保底；
   - 切后端后必须重建向量（不同后端的向量空间不完全一致）。
   - 通过验收后，后续打包就用 ONNX Runtime，不再随包带 PyTorch。
2. **OCR：让截图/文档成为独立可搜索字段**
   - 本机 OCR（候选 RapidOCR/PaddleOCR ONNX），保留 `is_screen` 标记，不进普通照片召回；
   - 单独建“图片文字”索引，用户显式选择“搜索图片文字”时才检索；
   - 只在文字识别置信度足够时展示，不把噪声截图混回普通照片/回忆。
3. **混合检索 + 评测集**
   - 保留结构化过滤；CLIP 做语义召回；OCR/FTS、标签、人脸等作为独立信号；先做简单融合与可解释权重；
   - 扩充真实查询集（尤其失败例子，如细粒度属性、组合条件、否定），每个改动都跑回归。

### 随后做（P1）

- **模型升级/多向量重排**：在自建 177 张基准上比较更强中文/多语言 CLIP、SigLIP2、ONNX 量化版；
  需要时加一个小的 reranker / VLM 校验候选（尤其处理“没有答案”）。
- **本地 caption（小 VLM）**：像 LibrePhotos 的 LFM2.5-VL 此类小模型，给图片生成可搜索描述；
  作为可选能力/模型按需下载，不成为核心依赖。
- **人脸**：检测→embedding→聚类→命名/合并/拆分/忽略；必须先做纠错 UI。
- **选片/去重/回忆**：dHash + 并查集近重复分组；美学/清晰度评分；可编辑事件/封面；Memories 页面。
- **扫描性能**：JPEG draft 解码（当前 `load_image` ~135 ms/张）、批量元数据、一次解码/一次哈希；
  大库虚拟滚动；从 LibrePhotos 的优化清单逐条对比。

### 不做 / 暂缓

- 不自建 Postgres + VectorChord + 多用户服务端；保持单机模块化单体（Engine/Service/UI）。
- 不依赖公共 AI API 做核心识别（HomeGallery 模式）；最多是显式选择的可选增强。
- 不在模型/评测没稳定前再打包或发版本；版本仍为 0.5。
- 不把“人脸/回忆视频”当唯一卖点；这些大项目都已覆盖。差异化是：**免部署、中文优先、本地私有、
  从一句话搜照片到家庭回忆的一体化体验**。

## 验收基线（来自 177 张真实相册）

- 查询：17 条语义/时间组合 + 1 条日粒度 + 5 条不存在主题 + 8 条纯时间过滤。
- 屏幕/文档过滤：38/38 召回（3 张会议投影属误判但本身是屏幕内容）。
- 当前 PyTorch + 屏幕过滤前：语义 P@10 0.62 / 相对召回@20 0.956；时间+语义 P@10 0.829 / 相对召回 1.0 / nDCG 0.991。
- 目标不是“看起来更聪明”，而是每次改动都有同一套数字可对比。

## 2026-12-20 ONNX Runtime 实验结论（已落地为可选后端）

导出的两个 tower：

| 文件 | 体积 |
|---|---:|
| image_fp32 + text_fp32 | 约 753 MB（与 PyTorch 权重同量级） |
| image_int8 + text_int8 | 约 191 MB（87 + 103 MB；动态 INT8） |

- fp32 ONNX 与 PyTorch：图像/文本向量余弦 ≈ 1.0；177 张检索指标完全一致
  （语义 P@10 0.62、nDCG@10 0.909；时间+语义 P@10 0.829、nDCG@10 0.991）。
- INT8 ONNX：语义 P@10 0.61、nDCG@10 0.878；时间+语义 P@10 0.814、nDCG@10 0.981，
  相对召回@20 0.921 不变。质量有小幅下降，但模型从约 753 MB 降到 191 MB。
- 同一批 16 张图（预热后，CPU）：PyTorch ~4.1s，ONNX fp32 ~3.2s，ONNX int8 ~1.1s。
  177 张重嵌入（含读图）：fp32 ~48s、int8 ~37s；旧 PyTorch 全量索引 ~77s。

实现：`scripts/export_onnx.py` 导出/量化；`mediaking/embed_onnx.py` 的 `OnnxEmbedder`；
`MEDIAKING_BACKEND=onnx` + `MEDIAKING_ONNX_VARIANT=int8|fp32` 启用。**默认仍是 PyTorch**，
切换后端必须重建向量索引。下一步：验证 int8 在更多相册上的稳定性，再决定是否成默认；
然后做 OCR 截图文字索引。

## 2026-12-20 第二相册复核：20150220 Camera（547 张 JPG + 58 段 MP4）

另一位 AI 在同一台机器上做了完整的 PyTorch vs ONNX INT8 新索引对照，产物在
`eval/real_2015/`（报告 `REPORT.md`、两个 SQLite、审计 JSON、分歧联系表）。核心结果：

- 全量端到端耗时：PyTorch **686.3 s** vs INT8 **555.4 s**，只快约 **19%**；这个相册的视频
  解码/抽帧占大头，说明 INT8 的收益主要在图片前向，不应宣传成整体“快 3–4 倍”。
- 可搜索照片 486→463、视频 56→55；两组均有 0 跳过、增量 0 变更、年份/单日过滤完全一致；
  56→55 段视频的 924→905 帧都带有效时间点，Web 视频搜索 / `best_t` / 缩略图 / 原视频字节校验通过。
- 10 条检索抽查：Top10 重合约 8–10 条；多数首条一致，`大瀑布` 等首条视频/时段不同，但都合理。
  这是小样本抽查，**不是**标注召回率评测。
- **关键问题——INT8 下屏幕过滤阈值失准**：605 个文件中 32 个判定不同。INT8 多排除了 27 张照片
  和 1 段视频，同时放回了 PyTorch 排除的 4 张照片。联系表显示 INT8 多拦的既有真文档，也有普通
  街景、室内、夜景照片；共同向量的余弦均值约 0.969（最低约 0.90）。原阈值（mean 0.012 / max 0.022）
  是在 fp32 上校准的，不能直接用于 INT8。
- 用 2014 手工标注（177 张/38 屏幕）与 2015 当前 PyTorch 判定作参照重新扫描阈值：INT8 的
  `mean>=0.020 或 max>=0.026` 显著减少误杀（2014：36/38 召回、2 FP；2015：45/61、1 FP，
  其余 16 张漏拦）。**更安全，但仍不完美**；因此默认继续是 PyTorch，INT8 仅作实验性/省空间后端，
  在更多标注相册验证前不切换默认。

下一步（已排定）：屏幕过滤与量化后端解耦/分别校准后，再做 OCR 截图文字索引；
`20150220 Camera` 与 32 个分歧样本保留为第二回归集。

## 2026-12-20 OCR 文本索引（已落地第一版）

- `pip install -e ".[ocr]"` 可选依赖：RapidOCR（PP-OCRv6 ONNX，中文）；
- 新表 `ocr_text(media_id, text, line_count, mean_score, ocr_at)`，只对 `is_screen=1` 媒体运行；
- `index_folder` 自动补齐尚未 OCR 的屏幕照片（新增/旧库均可），进度事件 stage=`ocr`；
- `mediaking search-text "发票 12345"` / `POST /api/search-text` / Web「也搜图片文字」独立结果区；
- 低置信度行（<0.5，可调）丢弃；没有文字/识别失败也记一行空文本，避免反复重试；
- 实测 3 张 2014 屏幕照片（14.7 s）可识别姓名、号码、城市等；161 张旧库全量重识别仍是待跑的长任务。
- 尚未做 FTS5/向量召回 OCR 结果；当前是多词 AND 的 `LIKE` 子串搜索（小库够用）。

### 全量 OCR 结果（本地 737 条测试库）

已通过真实 `mediaking index` 的 OCR 补齐路径跑完剩余 158 张（自动识别已有 OCR 缺口，不需要重新提取向量）：

- **161 张屏幕/文档全部处理，150 张（93.2%）有识别文字，11 张为空**；
- 共 8,355 行、约 10 万字符；平均 52 行/张（最多 339 行），有文字图片的平均行置信度 0.94、中位数 0.969；
- 剩余 158 张耗时 541.8 s（约 3.4 s/张），包含 RapidOCR 模型加载；上次 3 张耗时 14.7 s；
- 真实查询抽检：`徐昕`→1 张、`发票`→2 张、`保险`→8 张、`正面管教`→1 张、`浦东`→6 张、`电话`→12 张；
- `LIKE` 全文扫描（161 张，8,355 行）单次查询约 **0.6–1.5 ms**（50 次平均 0.64 ms）。
  **暂不引入 FTS5**：当前规模下没有收益，等 OCR 图片数量上万或查询明显变慢再升级；
- 重要说明：OCR 行置信度高不等于内容正确（可能出现乱码/错字），上述只是覆盖率和速度；下一步应做人工
  标注的 OCR 文本召回集，并考虑把 OCR 命中与 CLIP 排序做混合展示。
