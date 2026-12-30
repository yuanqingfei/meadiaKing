/* MediaKing local Web UI. No frameworks, no external requests: everything is served from 127.0.0.1. */
(() => {
  "use strict";

  const $id = (id) => document.getElementById(id);
  const ACTIVE_STATES = new Set(["queued", "running", "paused", "pausing", "cancelling"]);
  const RAW_EXTS = new Set([
    ".nef", ".nrw", ".cr3", ".cr2", ".crw", ".raf", ".dng", ".raw",
    ".arw", ".srf", ".sr2", ".orf", ".rw2", ".rwl", ".pef", ".srw",
    ".3fr", ".iiq", ".dcr", ".kdc", ".mrw", ".erf",
  ]);
  const PREVIEW_ONLY_EXTS = new Set([".heic", ".heif", ".tif", ".tiff", ...RAW_EXTS]);
  const fileExt = (name) => {
    const s = String(name || "");
    const idx = s.lastIndexOf(".");
    return idx >= 0 ? s.slice(idx).toLowerCase() : "";
  };

  const state = {
    stats: null,
    searched: false,
    busy: false,
    loadingMore: false,
    searchSeq: 0,
    currentQuery: "",
    hasMore: false,
    nextOffset: null,
    totalMatched: null,
    totalGroups: null,
    candidateCount: 0,
    coveredItems: 0,
    relevanceFloor: null,
    lowDividerShown: false,
    isSemantic: false,
    collapseBursts: false,
    job: null,
    jobTimer: null,
    toastTimer: null,
    searchHits: [],
    ocrHits: [],
    gallery: null,
    pickerCurrent: "",
    pickerParent: null,
    pickerNativeAvailable: false,
    remote: false,
    people: null,
    places: null,
    peopleShown: 60,
    peoplePicked: new Set(),            // groups ticked in the people window
    dragPeople: null,                   // groups being dragged
    showHidden: false,
    person: null,
    personHits: [],
    removed: { hits: [], next: null, picked: new Set() },     // single faces in the recycle bin
    personPicked: new Set(),
    excluded: { view: "hidden", total: 0, hits: [], picked: new Set(), busy: false },
    resident: false,
  };

  // ---------------------------------------------------------------- utilities
  const pad2 = (n) => String(n).padStart(2, "0");

  function toDate(iso) {
    if (!iso) return null;
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? null : d;
  }

  function fmtDateTime(iso) {
    const d = toDate(iso);
    if (!d) return "时间未知";
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  }

  function fmtMonthRange(range) {
    if (!range || !range.min || !range.max) return "—";
    const a = toDate(range.min);
    const b = toDate(range.max);
    if (!a || !b) return "—";
    return `${a.getFullYear()}.${pad2(a.getMonth() + 1)} – ${b.getFullYear()}.${pad2(b.getMonth() + 1)}`;
  }

  function fmtClock(iso) {
    const d = toDate(iso);
    if (!d) return "";
    return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  }

  function placeLabel(hit) {
    if (!hit.city) return "无定位";
    if (hit.place_near) return `${hit.city}附近`;
    return hit.district && !hit.district.startsWith(hit.city) ? `${hit.city} · ${hit.district}` : hit.city;
  }

  function shortModel(name) {
    if (!name) return "—";
    return String(name).split("/").pop();
  }

  /** Everything outside an open window ignores clicks, so floating elements move into the top one. */
  function intoTopWindow(el) {
    const host = [...document.querySelectorAll("dialog[open]")].pop() || document.body;
    if (el.parentNode !== host) host.append(el);
  }

  /** ``action`` is an optional ``{label, run}`` button; the message then stays longer. */
  function showToast(message, isError = false, action = null) {
    const el = $id("toast");
    intoTopWindow(el);
    el.textContent = message;
    if (action) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "toast-action";
      btn.textContent = action.label;
      btn.addEventListener("click", action.run, { once: true });
      el.append(btn);
    }
    el.classList.toggle("error", Boolean(isError));
    el.hidden = false;
    if (el.showPopover) {           // above an open dialog, which would cover it otherwise
      if (el.matches(":popover-open")) el.hidePopover();
      el.showPopover();
    }
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      if (el.hidePopover) el.hidePopover();
      el.hidden = true;
    }, action ? 12000 : (isError ? 6000 : 3800));
  }

  function showLoginScreen(message = "") {
    const screen = $id("loginScreen");
    screen.hidden = false;
    const errEl = $id("loginError");
    if (message) {
      errEl.textContent = message;
      errEl.hidden = false;
    } else {
      errEl.hidden = true;
    }
    setTimeout(() => $id("loginPassword").focus(), 20);
  }

  function hideLoginScreen() {
    $id("loginScreen").hidden = true;
    $id("loginError").hidden = true;
    $id("loginPassword").value = "";
  }

  function renderGpu(info) {
    if (!info) return;
    const box = $id("indexGpu");
    if (!box.disabled) box.checked = info.enabled;
    $id("gpuStatus").textContent = [info.device, info.reason || "更改在下一批生效"].join(" · ");
  }

  async function saveGpu() {
    const box = $id("indexGpu");
    box.disabled = true;
    try {
      const data = await postJson("/api/settings/index-gpu", { enabled: box.checked });
      renderGpu(data.index_gpu);
    } catch (err) {
      box.checked = !box.checked;
      showToast(err.message, true);
    } finally {
      box.disabled = false;
    }
  }

  function renderAutoIndex(info) {
    if (!info) return;
    const select = $id("autoIndexSelect");
    const mins = Number(info.minutes || 0);
    const key = String(mins);
    if (!Array.from(select.options).some((opt) => opt.value === key)) {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = `每 ${mins} 分钟自动巡检`;
      select.appendChild(opt);
    }
    if (document.activeElement !== select) select.value = key;
    const hint = $id("autoIndexHint");
    if (mins > 0) {
      hint.textContent = info.last_check_at
        ? `上次巡检：${fmtClock(info.last_check_at)} · 每 ${mins} 分钟自动增量扫描`
        : `已开启，每 ${mins} 分钟自动巡检一次`;
    } else {
      hint.textContent = "适合配合 Syncthing 或手机导入自动入库";
    }
  }

  async function requestJson(path, options = {}) {
    let res;
    try {
      res = await fetch(path, options);
    } catch (_err) {
      throw new Error("无法连接本机 MediaKing 服务，请确认应用仍在运行。");
    }
    let data = null;
    const text = await res.text();
    if (text) {
      try { data = JSON.parse(text); } catch (_err) { data = null; }
    }
    if (!res.ok) {
      const message = (data && data.error && data.error.message) || `请求失败（HTTP ${res.status}）`;
      const err = new Error(message);
      err.status = res.status;
      err.code = data && data.error ? data.error.code : null;
      if (res.status === 401 && path !== "/api/login" && path !== "/api/health") {
        showLoginScreen();
      }
      throw err;
    }
    if (data === null) throw new Error("本机服务返回了无法解析的数据。");
    return data;
  }

  function postJson(path, body) {
    return requestJson(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  // ---------------------------------------------------------------- stats / layout
  function renderStats(stats) {
    state.stats = stats;
    const has = stats.total > 0;
    $id("statPhotos").textContent = has ? String(stats.photos) : "0";
    $id("statVideos").textContent = has ? String(stats.videos) : "0";
    $id("statAudios").textContent = has ? String(stats.audios || 0) : "0";
    $id("statRange").textContent = stats.range ? fmtMonthRange(stats.range) : "—";
    $id("statGeo").textContent = has ? `${stats.geotagged} / ${stats.total}` : "—";
    $id("statModel").textContent = stats.model ? shortModel(stats.model) : "—";
    $id("statModel").title = stats.model || "";
    $id("dbInfo").textContent = stats.db_path || "—";
    $id("dbInfoFooter").textContent = stats.db_path ? `索引：${stats.db_path}` : "";
    renderGpu(stats.index_gpu);
    renderAutoIndex(stats.auto_index);
    const excluded = Number(stats.excluded_screen || 0);
    const excludedNote = $id("excludedNote");
    if (excluded > 0 || stats.restored_by_user > 0) {
      excludedNote.hidden = false;
      let note = `已自动隔离 ${excluded} 张截图/文档照片（不参与搜索和回忆）。`;
      if (stats.ocr_with_text) note += ` 其中 ${stats.ocr_with_text} 张已识别出图片文字，可勾选“也搜图片文字”。`;
      $id("excludedText").textContent = note;
    } else {
      excludedNote.hidden = true;
    }

    const capability = $id("videoCapability");
    const caps = stats.capabilities || null;
    if (caps && caps.video_ready) {
      capability.hidden = false;
      capability.classList.remove("warn");
      capability.textContent = caps.ffprobe
        ? "视频支持已就绪：ffmpeg + ffprobe。"
        : "视频支持已就绪：使用 ffmpeg（没有 ffprobe，拍摄时间/位置会从 ffmpeg 元数据回退解析）。";
    } else if (caps) {
      capability.hidden = false;
      capability.classList.add("warn");
      capability.textContent = "未检测到 ffmpeg：索引会跳过视频。请安装 FFmpeg，或在项目环境中安装 imageio-ffmpeg 后重启应用。";
    } else {
      capability.hidden = true;
    }
  }

  function populateFolderField(stats, force = false) {
    const field = $id("folderInput");
    if (!force && document.activeElement === field) return;
    const canOcr = !stats || stats.ocr_available !== false;
    document.querySelector(".ocr-toggle").hidden = !canOcr;
    $id("startOcrBtn").hidden = !canOcr;
    if (!canOcr) $id("includeText").checked = false;
    const known = stats && Array.isArray(stats.folders) ? stats.folders : [];
    const folders = stats && Array.isArray(stats.last_folders) && stats.last_folders.length ? stats.last_folders : known;
    const shown = field.value.split(/\r?\n/).map((l) => l.trim());
    const others = known.filter((f) => !(field.value.trim() ? shown : folders).includes(f));
    $id("knownFolders").hidden = !others.length;
    $id("knownFolders").textContent = `其他已索引的文件夹（不用重复填写）：${others.join("、")}`;
    if (folders.length) {
      if (force || !field.value.trim()) field.value = folders.join("\n");
    } else if (!field.value.trim()) {
      try { field.value = localStorage.getItem("mediaking.lastFolders") || ""; } catch (_err) { /* ignore */ }
    }
  }

  function applyLibraryState() {
    const has = state.stats && state.stats.total > 0;
    $id("searchCard").hidden = !has;
    $id("emptyState").hidden = has;
    if (!has) {
      $id("welcome").hidden = true;
      $id("resultSection").hidden = true;
      $id("ocrSection").hidden = true;
      return;
    }
    if (!state.searched) $id("welcome").hidden = false;
  }

  async function refreshStats() {
    const stats = await requestJson("/api/stats");
    renderStats(stats);
    populateFolderField(stats, false);
    applyLibraryState();
    return stats;
  }

  // ---------------------------------------------------------------- search
  function buildCard(hit, index) {
    const card = document.createElement("article");
    card.className = "card";

    const link = document.createElement("a");
    link.className = "card-media";
    link.href = `/api/view/${hit.id}`;
    link.target = "_blank";
    link.rel = "noopener";
    link.title = hit.kind === "audio" ? "打开音频" : "打开原图 / 原视频";
    link.setAttribute("aria-label", `打开 ${hit.name}`);
    link.addEventListener("click", (ev) => {
      if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
      ev.preventDefault();
      openGallery("results", index);
    });

    if (hit.kind === "audio") {
      const audioThumb = document.createElement("div");
      audioThumb.className = "audio-thumb";
      audioThumb.setAttribute("aria-hidden", "true");
      audioThumb.textContent = "♪";
      link.appendChild(audioThumb);
    } else {
      const img = document.createElement("img");
      img.loading = "lazy";
      img.decoding = "async";
      img.alt = "";
      img.width = 480;
      img.height = 360;
      let thumb = `/api/thumb/${hit.id}?size=480`;
      if (hit.kind === "video" && hit.best_t !== null && hit.best_t !== undefined) {
        thumb += `&t=${encodeURIComponent(hit.best_t)}`;
      }
      img.src = thumb;
      img.addEventListener("error", () => { img.style.opacity = "0.18"; }, { once: true });
      link.appendChild(img);
    }

    if (hit.kind === "video") {
      const badge = document.createElement("span");
      badge.className = "kind-badge";
      badge.textContent = (hit.best_t !== null && hit.best_t !== undefined)
        ? `视频 · ${Math.round(hit.best_t)}s`
        : "视频";
      link.appendChild(badge);
    } else if (hit.kind === "audio") {
      const badge = document.createElement("span");
      badge.className = "kind-badge";
      badge.textContent = "音频";
      link.appendChild(badge);
    } else if (RAW_EXTS.has(fileExt(hit.name))) {
      const badge = document.createElement("span");
      badge.className = "kind-badge";
      badge.textContent = `RAW · ${fileExt(hit.name).slice(1).toUpperCase()}`;
      link.appendChild(badge);
    }
    if (hit.score !== null && hit.score !== undefined) {
      const score = document.createElement("span");
      score.className = "score-badge";
      score.textContent = Number(hit.score).toFixed(3);
      score.title = "CLIP 图文相似度，仅在同一次查询的候选之间相对比较";
      link.appendChild(score);
    }
    if (hit.burst_count && hit.burst_count > 1) {
      card.classList.add("is-burst");
      const burst = document.createElement("span");
      burst.className = "burst-badge";
      burst.textContent = `连拍 ×${hit.burst_count}`;
      burst.title = `已折叠 ${hit.burst_count} 张相近连拍，点开可在灯箱内查看全部`;
      link.appendChild(burst);
    }
    card.appendChild(link);

    const body = document.createElement("div");
    body.className = "card-body";

    const name = document.createElement("div");
    name.className = "card-name";
    name.textContent = hit.kind === "audio" && hit.title ? hit.title : hit.name;
    name.title = hit.name;
    body.appendChild(name);

    const meta = document.createElement("div");
    meta.className = "card-meta";
    const when = document.createElement("span");
    when.textContent = fmtDateTime(hit.taken_at);
    const where = document.createElement("span");
    where.textContent = hit.kind === "audio"
      ? (hit.artist || hit.album || "音频")
      : placeLabel(hit);
    if (hit.address) where.title = hit.address;
    meta.appendChild(when);
    meta.appendChild(where);
    body.appendChild(meta);

    card.appendChild(body);
    return card;
  }

  function updateResultMeta() {
    const shown = state.searchHits.length;
    const el = $id("resultMeta");
    if (shown === 0) {
      el.textContent = "0 条结果";
      return;
    }
    if (!state.isSemantic) {
      if (state.collapseBursts) {
        el.textContent = state.hasMore
          ? `共 ${state.totalMatched} 条匹配（折叠后 ${state.totalGroups} 组）· 已显示 ${shown} 组（涵盖 ${state.coveredItems} 条）· 按拍摄时间排序`
          : `共 ${state.totalMatched} 条匹配 · 已折叠为 ${shown} 组 · 按拍摄时间排序`;
      } else {
        el.textContent = state.hasMore
          ? `共 ${state.totalMatched} 条匹配 · 已显示 ${shown} 条 · 按拍摄时间排序`
          : `共 ${state.totalMatched} 条匹配 · 按拍摄时间排序`;
      }
      return;
    }
    if (state.collapseBursts) {
      const cover = state.coveredItems > shown ? `（合并连拍后涵盖 ${state.coveredItems} 条）` : "";
      el.textContent = state.hasMore
        ? `已显示 ${shown} 组结果${cover} · 按图文相似度从高到低排序`
        : `共 ${shown} 组结果${cover} · 按图文相似度从高到低排序`;
    } else {
      el.textContent = state.hasMore
        ? `已显示 ${shown} 条结果（候选 ${state.candidateCount} 条）· 按图文相似度从高到低排序`
        : `共 ${shown} 条结果 · 按图文相似度从高到低排序`;
    }
  }

  function updateLoadMore() {
    const wrap = $id("loadMoreWrap");
    if (!state.hasMore) {
      wrap.hidden = true;
      return;
    }
    wrap.hidden = false;
    const btn = $id("loadMoreBtn");
    btn.disabled = state.loadingMore;
    btn.textContent = state.loadingMore ? "加载中…" : "加载更多";
    const hint = $id("loadMoreHint");
    if (state.collapseBursts && state.totalGroups !== null && state.totalGroups !== undefined) {
      hint.textContent = `还可加载 ${Math.max(0, state.totalGroups - state.searchHits.length)} 组`;
    } else if (!state.isSemantic && state.totalMatched !== null && state.totalMatched !== undefined) {
      hint.textContent = `还可加载 ${Math.max(0, state.totalMatched - state.searchHits.length)} 条`;
    } else {
      hint.textContent = "按相关度继续向后加载";
    }
  }

  function appendResultBatch(hits, startIndex) {
    const grid = $id("results");
    const frag = document.createDocumentFragment();
    hits.forEach((hit, i) => {
      const overall = startIndex + i;
      if (!state.lowDividerShown && hit.low_relevance && overall > 0) {
        state.lowDividerShown = true;
        const divider = document.createElement("div");
        divider.className = "relevance-divider";
        divider.setAttribute("role", "separator");
        const span = document.createElement("span");
        if (state.relevanceFloor !== null && state.relevanceFloor !== undefined) {
          span.textContent = `以下结果相关度较低（相似度 < ${Number(state.relevanceFloor).toFixed(3)}），仅供参考`;
        } else {
          span.textContent = "以下结果相关度较低，仅供参考";
        }
        divider.appendChild(span);
        frag.appendChild(divider);
      }
      frag.appendChild(buildCard(hit, overall));
    });
    grid.appendChild(frag);
  }

  function renderResults(data) {
    state.searched = true;
    state.currentQuery = data.query || "";
    state.hasMore = Boolean(data.has_more);
    state.nextOffset = data.next_offset !== undefined ? data.next_offset : null;
    state.totalMatched = data.total_matched !== undefined ? data.total_matched : null;
    state.totalGroups = data.total_groups !== undefined ? data.total_groups : null;
    state.candidateCount = Number(data.candidate_count || 0);
    state.coveredItems = Number(data.collapsed_items || 0);
    state.relevanceFloor = data.relevance_floor !== undefined ? data.relevance_floor : null;
    state.lowDividerShown = false;
    state.isSemantic = Boolean(data.semantic);
    state.collapseBursts = Boolean(data.collapse_bursts);

    $id("welcome").hidden = true;
    $id("resultSection").hidden = false;

    const chips = $id("parseChips");
    chips.replaceChildren();
    const explain = data.explain && data.explain.length ? data.explain : ["无过滤条件"];
    for (const line of explain) {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = line;
      chips.appendChild(chip);
    }

    const warning = $id("confidenceWarning");
    const confidence = data.confidence;
    if (confidence && confidence.level === "low") {
      $id("confidenceText").textContent = confidence.message ||
        "没有找到足够确定的结果，下面的结果可能不相关。";
      warning.hidden = false;
    } else {
      warning.hidden = true;
    }

    state.searchHits = data.hits || [];
    $id("noResults").hidden = state.searchHits.length !== 0;
    $id("results").replaceChildren();
    appendResultBatch(state.searchHits, 0);
    updateResultMeta();
    updateLoadMore();
  }

  function buildOcrCard(hit, index) {
    const card = document.createElement("a");
    card.className = "ocr-card";
    card.href = `/api/view/${hit.id}`;
    card.target = "_blank";
    card.rel = "noopener";
    card.title = "打开原图";
    card.addEventListener("click", (ev) => {
      if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
      ev.preventDefault();
      openGallery("ocr", index);
    });

    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = "";
    img.src = `/api/thumb/${hit.id}?size=240`;
    card.appendChild(img);

    const body = document.createElement("div");
    body.className = "ocr-card-body";
    const snippet = document.createElement("div");
    snippet.className = "ocr-snippet";
    snippet.textContent = hit.snippet || "（无文字片段）";
    body.appendChild(snippet);
    const meta = document.createElement("div");
    meta.className = "ocr-meta";
    const fuzzy = hit.match_type === "fuzzy" ? " · 近似匹配（OCR 可能漏字）" : "";
    meta.textContent = `${fmtDateTime(hit.taken_at)} · ${hit.city || "无定位"} · ${hit.name}${fuzzy}`;
    body.appendChild(meta);
    card.appendChild(body);
    return card;
  }

  function hideOcrResults() {
    $id("ocrSection").hidden = true;
    $id("ocrResults").replaceChildren();
    state.ocrHits = [];
  }

  async function runTextSearch(query, topK) {
    $id("ocrSection").hidden = false;
    $id("ocrResults").replaceChildren();
    state.ocrHits = [];
    $id("noOcrResults").hidden = true;
    $id("ocrMeta").textContent = "正在搜索图片文字…";
    try {
      const data = await postJson("/api/search-text", { query, top_k: topK });
      $id("ocrMeta").textContent = data.count
        ? `${data.count} 个图片文字匹配 · 只来自屏幕/文档照片`
        : "0 个图片文字匹配";
      $id("noOcrResults").hidden = data.count !== 0;
      state.ocrHits = data.hits || [];
      const frag = document.createDocumentFragment();
      data.hits.forEach((hit, index) => frag.appendChild(buildOcrCard(hit, index)));
      $id("ocrResults").appendChild(frag);
    } catch (err) {
      state.ocrHits = [];
      $id("ocrMeta").textContent = "图片文字搜索失败";
      showToast(err.message || String(err), true);
    }
  }

  // ---------------------------------------------------------------- gallery
  function galleryItems(source) {
    if (source === "person") return state.personHits;
    if (source === "removed") return state.removed.hits;
    if (source === "excluded") return state.excluded.hits;
    return source === "ocr" ? state.ocrHits : state.searchHits;
  }

  function openGallery(source, index) {
    const items = galleryItems(source);
    if (!items.length) return;
    state.gallery = {
      source,
      index: Math.max(0, Math.min(Number(index) || 0, items.length - 1)),
      burstIndex: 0,
    };
    const dialog = $id("galleryDialog");
    if (!dialog.open) dialog.showModal();
    renderGallery();
  }

  function closeGallery() {
    const dialog = $id("galleryDialog");
    if (dialog.open) dialog.close();
  }

  function stepGallery(delta) {
    if (!state.gallery) return;
    const items = galleryItems(state.gallery.source);
    if (items.length < 2) return;
    state.gallery.index = (state.gallery.index + delta + items.length) % items.length;
    state.gallery.burstIndex = 0;
    renderGallery();
  }

  function renderGallery() {
    if (!state.gallery) return;
    const items = galleryItems(state.gallery.source);
    if (!items.length) {
      closeGallery();
      return;
    }
    state.gallery.index = Math.min(state.gallery.index, items.length - 1);
    const index = state.gallery.index;
    const groupHit = items[index];
    const burstItems = (state.gallery.source === "results" && Array.isArray(groupHit.burst_items) && groupHit.burst_items.length > 1)
      ? groupHit.burst_items
      : null;
    const burstIdx = burstItems
      ? Math.max(0, Math.min(state.gallery.burstIndex || 0, burstItems.length - 1))
      : 0;
    if (burstItems) state.gallery.burstIndex = burstIdx;
    const hit = burstItems ? burstItems[burstIdx] : groupHit;
    const isVideo = hit.kind === "video";
    const isAudio = hit.kind === "audio";
    const typeLabel = isVideo ? "视频" : (isAudio ? "音频" : "照片");

    $id("galleryTitle").textContent = isAudio && hit.title ? hit.title : (hit.name || "媒体");
    let meta = `${fmtDateTime(hit.taken_at)} · ${isAudio ? (hit.artist || "音频") : (hit.address || hit.city || "无定位")} · ${typeLabel}`;
    if (isAudio && hit.album) meta += ` · ${hit.album}`;
    if (hit.score !== null && hit.score !== undefined) {
      meta += ` · 相似度 ${Number(hit.score).toFixed(3)}`;
    }
    $id("galleryMeta").textContent = meta;
    $id("galleryCounter").textContent = `${index + 1} / ${items.length}`;
    $id("galleryOriginal").href = `/api/view/${hit.id}`;
    const openLabel = isVideo ? "打开原视频" : (isAudio ? "打开音频" : "打开原图");
    $id("galleryOpen").textContent = openLabel;
    $id("galleryOpen").dataset.media = String(hit.id);
    $id("galleryOpen").hidden = state.remote;          // a phone can only look at it in the browser
    $id("galleryOriginal").textContent = state.remote ? openLabel : "在浏览器看";
    $id("galleryPrev").disabled = items.length < 2;
    $id("galleryNext").disabled = items.length < 2;
    $id("gallerySource").textContent = { ocr: "图片文字匹配", person: "人物照片", removed: "人脸回收站", excluded: "被隔离的图片" }[state.gallery.source] || "搜索结果";
    renderGalleryFaces(hit);
    renderGalleryFolder(hit);

    const media = $id("galleryMedia");
    media.replaceChildren();
    if (isVideo) {
      const video = document.createElement("video");
      video.controls = true;
      video.playsInline = true;
      video.preload = "metadata";
      video.src = `/api/media/${hit.id}`;
      let poster = `/api/thumb/${hit.id}?size=1024`;
      if (hit.best_t !== null && hit.best_t !== undefined) {
        poster += `&t=${encodeURIComponent(hit.best_t)}`;
      }
      video.poster = poster;
      video.addEventListener("error", () => {
        showToast("无法在页面播放这个视频，试试“打开原视频”。", true);
      }, { once: true });
      media.appendChild(video);
    } else if (isAudio) {
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "metadata";
      audio.src = `/api/media/${hit.id}`;
      audio.addEventListener("error", () => {
        showToast("无法在页面播放这个音频，试试“打开音频”。", true);
      }, { once: true });
      media.appendChild(audio);
    } else {
      const img = document.createElement("img");
      img.alt = hit.name || "";
      img.decoding = "async";
      if (PREVIEW_ONLY_EXTS.has(fileExt(hit.name))) {
        img.src = `/api/thumb/${hit.id}?size=1600`;
      } else {
        img.src = `/api/media/${hit.id}`;
        img.addEventListener("error", () => {
          if (img.dataset.fallback) return;
          img.dataset.fallback = "1";
          img.src = `/api/thumb/${hit.id}?size=1600`;
        });
      }
      media.appendChild(img);
    }

    const burstBar = $id("galleryBurstBar");
    const burstStrip = $id("galleryBurstStrip");
    burstStrip.replaceChildren();
    if (burstItems) {
      burstBar.hidden = false;
      $id("galleryBurstLabel").textContent = `同组连拍 ${burstIdx + 1} / ${burstItems.length}`;
      burstItems.forEach((member, i) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `burst-thumb${i === burstIdx ? " active" : ""}`;
        btn.title = `${member.name || ""} · ${fmtDateTime(member.taken_at)}`;
        btn.setAttribute("aria-label", `查看同组第 ${i + 1} 张`);
        btn.setAttribute("aria-pressed", i === burstIdx ? "true" : "false");
        const thumbImg = document.createElement("img");
        thumbImg.loading = "lazy";
        thumbImg.alt = "";
        let src = `/api/thumb/${member.id}?size=160`;
        if (member.kind === "video" && member.best_t !== null && member.best_t !== undefined) {
          src += `&t=${encodeURIComponent(member.best_t)}`;
        }
        thumbImg.src = src;
        btn.appendChild(thumbImg);
        btn.addEventListener("click", () => {
          if (!state.gallery) return;
          state.gallery.burstIndex = i;
          renderGallery();
        });
        burstStrip.appendChild(btn);
      });
    } else {
      burstBar.hidden = true;
    }
  }

  async function runSearch(rawQuery) {
    const query = String(rawQuery || "").trim();
    if (!query) {
      $id("query").focus();
      return;
    }
    if (!state.stats || state.stats.total === 0) {
      openIndexDialog();
      showToast("先添加照片文件夹并建立索引。");
      return;
    }
    if (state.busy) return;

    const seq = ++state.searchSeq;
    state.busy = true;
    state.loadingMore = false;
    if (state.stats.total > 0) $id("welcome").hidden = true;
    const button = $id("searchBtn");
    const oldLabel = button.textContent;
    button.disabled = true;
    button.textContent = "搜索中…";
    try {
      const topK = Number($id("topK").value) || 60;
      const collapseBursts = Boolean($id("collapseBursts").checked);
      const data = await postJson("/api/search", {
        query,
        top_k: topK,
        offset: 0,
        collapse_bursts: collapseBursts,
      });
      if (seq !== state.searchSeq) return;
      renderResults(data);
      if ($id("includeText").checked) {
        await runTextSearch(query, topK);
      } else {
        hideOcrResults();
      }
      const url = new URL(location.href);
      url.searchParams.set("q", query);
      history.replaceState(null, "", url);
    } catch (err) {
      if (seq !== state.searchSeq) return;
      showToast(err.message || String(err), true);
      if (!state.searched) applyLibraryState();
    } finally {
      if (seq === state.searchSeq) {
        state.busy = false;
        button.disabled = false;
        button.textContent = oldLabel;
      }
    }
  }

  async function loadMoreResults() {
    if (state.busy || state.loadingMore || !state.hasMore || state.nextOffset === null || !state.currentQuery) {
      return;
    }
    const seq = state.searchSeq;
    const reqQuery = state.currentQuery;
    const reqOffset = state.nextOffset;
    const reqCollapse = state.collapseBursts;
    state.loadingMore = true;
    updateLoadMore();
    try {
      const topK = Number($id("topK").value) || 60;
      const data = await postJson("/api/search", {
        query: reqQuery,
        top_k: topK,
        offset: reqOffset,
        collapse_bursts: reqCollapse,
      });
      if (seq !== state.searchSeq || state.currentQuery !== reqQuery || state.collapseBursts !== reqCollapse) {
        return;
      }
      const nextHits = data.hits || [];
      const startIndex = state.searchHits.length;
      state.searchHits = state.searchHits.concat(nextHits);
      state.hasMore = Boolean(data.has_more);
      state.nextOffset = data.next_offset !== undefined ? data.next_offset : null;
      state.coveredItems += Number(data.collapsed_items || 0);
      if (data.total_matched !== null && data.total_matched !== undefined) {
        state.totalMatched = data.total_matched;
      }
      if (data.total_groups !== null && data.total_groups !== undefined) {
        state.totalGroups = data.total_groups;
      }
      appendResultBatch(nextHits, startIndex);
      updateResultMeta();
      if (state.gallery && state.gallery.source === "results") {
        $id("galleryCounter").textContent = `${state.gallery.index + 1} / ${state.searchHits.length}`;
        $id("galleryPrev").disabled = state.searchHits.length < 2;
        $id("galleryNext").disabled = state.searchHits.length < 2;
      }
    } catch (err) {
      if (seq !== state.searchSeq) return;
      showToast(err.message || String(err), true);
    } finally {
      if (seq === state.searchSeq) {
        state.loadingMore = false;
        updateLoadMore();
      }
    }
  }

  // ---------------------------------------------------------------- index dialog / jobs
  function isActive(job) {
    return Boolean(job) && ACTIVE_STATES.has(job.state);
  }

  function openIndexDialog() {
    populateFolderField(state.stats, false);
    const dialog = $id("indexDialog");
    if (!dialog.open) dialog.showModal();
    if (!state.remote) loadRemoteSettings();
  }

  // ---------------------------------------------------------------- folder picker dialog
  function renderPickerRoots(roots) {
    const wrap = $id("pickerRoots");
    wrap.replaceChildren();
    for (const item of roots || []) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = item.label;
      chip.title = item.path;
      chip.dataset.path = item.path;
      chip.addEventListener("click", () => browsePickerDir(item.path));
      wrap.appendChild(chip);
    }
  }

  function highlightActivePickerRoot(current) {
    document.querySelectorAll("#pickerRoots .chip").forEach((chip) => {
      chip.classList.toggle("active", chip.dataset.path === current);
    });
  }

  async function browsePickerDir(targetPath = "") {
    const status = $id("pickerStatus");
    const list = $id("pickerDirList");
    status.textContent = "正在读取文件夹…";
    try {
      const qs = targetPath && targetPath.trim()
        ? `?path=${encodeURIComponent(targetPath.trim())}`
        : "";
      const data = await requestJson(`/api/fs/list${qs}`);
      state.pickerCurrent = data.current || "";
      state.pickerParent = data.parent || null;
      $id("pickerPathInput").value = state.pickerCurrent;
      $id("pickerUpBtn").disabled = !state.pickerParent;
      highlightActivePickerRoot(state.pickerCurrent);

      const count = Number(data.direct_media_count || 0);
      const countText = data.count_capped ? `${count}+` : String(count);
      status.textContent = `当前目录直接包含 ${countText} 个媒体文件（点击“添加此路径”后会递归扫描所有子目录）`;

      list.replaceChildren();
      const dirs = Array.isArray(data.dirs) ? data.dirs : [];
      if (!dirs.length) {
        const empty = document.createElement("div");
        empty.className = "picker-empty";
        empty.textContent = "此目录下没有子文件夹，可直接点击下方“添加此路径”。";
        list.appendChild(empty);
        return;
      }
      const frag = document.createDocumentFragment();
      for (const d of dirs) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "picker-dir-item";
        btn.setAttribute("role", "option");
        btn.title = d.path;
        const icon = document.createElement("span");
        icon.className = "picker-dir-icon";
        icon.setAttribute("aria-hidden", "true");
        icon.textContent = "▸";
        const name = document.createElement("span");
        name.className = "picker-dir-name";
        name.textContent = d.name;
        btn.append(icon, name);
        btn.addEventListener("click", () => browsePickerDir(d.path));
        frag.appendChild(btn);
      }
      list.appendChild(frag);
    } catch (err) {
      status.textContent = err.message || "无法读取该路径";
      showToast(err.message || "无法读取该路径", true);
    }
  }

  async function openFolderPicker() {
    const dialog = $id("folderPickerDialog");
    if (!dialog.open) dialog.showModal();
    const firstExisting = $id("folderInput").value
      .split(/\r?\n/)
      .map((l) => l.trim().replace(/^"|"$/g, ""))
      .find(Boolean) || "";
    try {
      const info = await requestJson("/api/fs/roots");
      renderPickerRoots(info.roots || []);
      state.pickerNativeAvailable = Boolean(info.native_picker);
      $id("pickerNativeBtn").hidden = !state.pickerNativeAvailable;
    } catch (err) {
      showToast(err.message || "读取目录列表失败", true);
    }
    await browsePickerDir(firstExisting);
  }

  async function pickNativeFolder() {
    const btn = $id("pickerNativeBtn");
    btn.disabled = true;
    try {
      const data = await postJson("/api/fs/pick-native", {
        initial_dir: state.pickerCurrent || $id("pickerPathInput").value || null,
      });
      if (data && data.path) {
        await browsePickerDir(data.path);
      }
    } catch (err) {
      showToast(err.message || "系统选择窗口打开失败", true);
    } finally {
      btn.disabled = false;
    }
  }

  function commitPickedFolder(startNow) {
    const chosen = ($id("pickerPathInput").value || state.pickerCurrent || "")
      .trim()
      .replace(/^"|"$/g, "");
    if (!chosen) {
      showToast("请先点选或粘贴一个文件夹路径。", true);
      $id("pickerPathInput").focus();
      return;
    }
    const field = $id("folderInput");
    const lines = field.value
      .split(/\r?\n/)
      .map((l) => l.trim().replace(/^"|"$/g, ""))
      .filter(Boolean);
    if (!lines.includes(chosen)) lines.push(chosen);
    field.value = lines.join("\n");
    try { localStorage.setItem("mediaking.lastFolders", field.value); } catch (_err) { /* ignore */ }
    $id("folderPickerDialog").close();
    if (startNow) {
      startIndex();
    } else {
      showToast(`已添加：${chosen}`);
    }
  }

  function statsLine(stats) {
    const parts = [];
    const photos = stats.photos || 0;
    const videos = stats.videos || 0;
    const audios = stats.audios || 0;
    const excluded = stats.excluded_screen || 0;
    const skipped = stats.skipped || 0;
    const removed = stats.removed || 0;
    const ocr = stats.ocr_processed || 0;
    if (photos || videos || audios || excluded || skipped || removed || ocr) {
      parts.push(`照片 ${photos} 张`);
      parts.push(`视频 ${videos} 段`);
      if (audios) parts.push(`音频 ${audios} 段`);
      if (excluded) parts.push(`排除屏幕/文档 ${excluded} 张`);
      if (ocr) parts.push(`OCR ${ocr} 张（${stats.ocr_with_text || 0} 张有文字）`);
      if (stats.skipped) parts.push(`跳过 ${stats.skipped} 个`);
      if (stats.removed) parts.push(`清理 ${stats.removed} 条已删除记录`);
      return `本次处理：${parts.join("，")}`;
    }
    if (stats.scanned !== undefined) {
      return `扫描 ${stats.scanned} 个文件，没有新增或变更。`;
    }
    return "";
  }

  function summaryDone(stats) {
    const t = stats && stats.totals ? stats.totals : null;
    if (!t) return "索引完成。";
    const extras = [];
    if (t.excluded_screen) extras.push(`排除屏幕/文档 ${t.excluded_screen} 张`);
    if (t.reclassified) extras.push(`重新分类 ${t.reclassified} 张旧照片`);
    if (t.ocr_processed) extras.push(`OCR ${t.ocr_processed} 张（${t.ocr_with_text || 0} 张有文字）`);
    if (t.moved) extras.push(`更新路径 ${t.moved} 个`);
    if (t.scan_errors) extras.push(`扫描错误 ${t.scan_errors} 处，未清理受影响目录的旧索引`);
    if (t.protected) extras.push(`保护了 ${t.protected} 条可能失效的索引，请检查目录`);
    if (t.skipped) extras.push(`跳过 ${t.skipped} 个`);
    if (t.removed) extras.push(`清理 ${t.removed} 条已删除记录`);
    if (!t.photos && !t.videos && !t.audios) {
      let text = `扫描 ${t.scanned || 0} 个文件，没有新增或更新的媒体。`;
      if (extras.length) text += `本次${extras.join("，")}。`;
      return text;
    }
    let text = `完成：新增/更新照片 ${t.photos || 0} 张、视频 ${t.videos || 0} 段、音频 ${t.audios || 0} 段`;
    if (extras.length) text += "，" + extras.join("，");
    return `${text}。`;
  }

  function renderJob(job) {
    if (!job) {
      $id("jobPanel").hidden = true;
      return;
    }
    const panel = $id("jobPanel");
    panel.hidden = false;
    const active = isActive(job);
    const p = job.progress || {};
    $id("startIndexBtn").disabled = false;
    $id("startIndexBtn").textContent = job.state === "paused" && job.kind === "index"
      ? "继续索引" : (active ? "加入队列" : "开始索引 / 更新");
    $id("openIndexBtn").textContent = active ? "索引进行中…" : "相册与索引";

    let label = "";
    let detail = "";
    let pct = null;
    const step = p.leftover ? "先完成上次剩余的：" : "第 2 步：";

    if (job.state === "queued") {
      label = "排队中…";
      detail = "准备开始索引…";
    } else if (job.state === "running") {
      label = "索引进行中…";
      switch (p.stage) {
        case "folder":
          detail = `准备处理：${p.folder || ""}`;
          break;
        case "leftover":
          detail = `先完成上次剩余的 ${Number(p.pending || 0).toLocaleString()} 个文件，不用重新清点；做完后再检查新增和变化的文件。正在加载模型…`;
          break;
        case "scanning":
          detail = p.recheck ? `正在检查新增和变化的文件，已检查 ${p.scanned} 个（已索引的内容都已保存）` : `第 1 步 / 共 2 步：正在清点文件，已发现 ${p.scanned} 个（尚未开始索引，此时中断不会保留进度）`;
          break;
        case "scan":
          detail = `共 ${p.scanned ?? 0} 个文件，其中 ${Math.max(0, (p.scanned ?? 0) - (p.pending ?? 0))} 个无需处理，待索引 ${p.pending ?? 0} 个`;
          if (p.removed) detail += `，清理 ${p.removed} 条已删除记录`;
          detail += (p.pending === 0)
            ? "。没有新增或变更。"
            : "，正在加载模型并提取向量…";
          break;
        case "photos":
          pct = p.total ? (Number(p.done) / Number(p.total)) * 100 : null;
          detail = `${step}正在索引照片 ${p.done ?? 0} / ${p.total ?? 0}${savedNote}`;
          break;
        case "videos":
          pct = p.total ? (Number(p.done) / Number(p.total)) * 100 : null;
          detail = `${step}正在索引视频 ${p.done ?? 0} / ${p.total ?? 0}${savedNote}`;
          break;
        case "audio":
          pct = p.total ? (Number(p.done) / Number(p.total)) * 100 : null;
          detail = `${step}正在索引音频 ${p.done ?? 0} / ${p.total ?? 0}${savedNote}`;
          break;
        case "ocr":
          pct = p.total ? (Number(p.done) / Number(p.total)) * 100 : null;
          detail = `正在识别图片文字 ${p.done ?? 0} / ${p.total ?? 0}（${p.with_text ?? 0} 张有文字）`;
          break;
        case "faces":
          pct = p.total ? (Number(p.done) / Number(p.total)) * 100 : null;
          detail = `正在识别人物 ${p.done ?? 0} / ${p.total ?? 0}（找到 ${p.faces ?? 0} 张人脸）`;
          break;
        case "altitudes":
          pct = p.total ? (Number(p.done) / Number(p.total)) * 100 : null;
          detail = `正在补读照片的海拔 ${p.done ?? 0} / ${p.total ?? 0}`;
          break;
        case "places":
          pct = p.total ? (Number(p.done) / Number(p.total)) * 100 : null;
          detail = `正在整理照片地点 ${p.done ?? 0} / ${p.total ?? 0}`;
          break;
        case "face_model":
          pct = p.total ? (Number(p.done) / Number(p.total)) * 100 : null;
          detail = "正在下载人脸模型（约 39 MB，只需一次）…";
          break;
        case "folder_done":
          detail = `${p.folder || ""} — ${statsLine(p.stats || {})}`;
          break;
        default:
          detail = "正在处理…";
      }
    } else if (job.state === "done") {
      label = `${jobKind(job)}完成`;
      pct = 100;
      detail = jobSummary(job);
    } else if (job.state === "error") {
      label = `${jobKind(job)}失败`;
      detail = job.error || "未知错误";
    }

    if (jobLabels[job.state]) label = jobLabels[job.state];
    if (job.kind !== "index" && job.state === "running") label = `${jobKind(job)}中…`;
    if (job.state === "paused") {
      detail = `${job.kind === "index" ? `未完成：${job.folders.join("、")}。` : ""}点「继续」接着做，已经索引过的文件会直接跳过。`;
    }
    if (job.state === "cancelled") detail = "已保留提交的索引。";
    $id("jobState").textContent = label;
    $id("jobDetail").textContent = detail;
    const progress = $id("jobProgress");
    if (pct === null) {
      progress.removeAttribute("value");
    } else {
      progress.value = Math.max(0, Math.min(100, pct));
    }
    $id("jobTime").textContent = active
      ? (job.started_at ? `开始于 ${fmtClock(job.started_at)}` : "")
      : (job.finished_at ? `完成于 ${fmtClock(job.finished_at)}` : "");
  }

  const savedNote = "。边处理边保存，中断后可接着做";

  const jobLabels = {
    paused: "已暂停", pausing: "正在暂停…", cancelling: "正在取消…", cancelled: "已取消"
  };

  const jobKind = (job) => ({ ocr: "文字识别", faces: "人物识别", places: "地点整理" }[job.kind] || "索引");

  function jobSummary(job) {
    if (job.kind === "places") {
      return `已整理 ${job.stats.processed} 个文件的地点，其中 ${job.stats.located} 个有地址${job.stats.altitudes ? `；补读海拔 ${job.stats.altitudes} 个` : ""}。`;
    }
    if (job.kind === "faces") {
      const s = job.stats;
      let text = `识别 ${s.processed} 个文件，找到 ${s.faces} 张人脸，目前共 ${s.people} 个人物。`;
      if (s.failed) text += `${s.failed} 个文件无法读取。`;
      if (s.missing) text += `${s.missing} 个文件不在原位置，下次再试。`;
      return text;
    }
    if (job.kind === "ocr" && job.stats.restored) {
      return `已识别 ${job.stats.processed} 张图片，${job.stats.with_text} 张含文字；${job.stats.restored} 张没有文字的照片已放回普通搜索。`;
    }
    return job.kind === "ocr"
      ? `识别 ${job.stats.processed} 张，其中 ${job.stats.with_text} 张有文字`
      : summaryDone(job.stats);
  }

  function renderQueue(jobs, memory, job) {
    const metrics = $id("jobMetrics");
    const parts = [];
    if (memory) {
      const mib = bytes => Math.round(bytes / 1048576);
      parts.push(`服务内存 ${mib(memory.rss)} MiB（峰值 ${mib(memory.peak)} MiB）`);
    }
    if (job?.state === "running" && job.progress?.items_per_second) {
      parts.push(`本阶段 ${job.progress.items_per_second.toFixed(2)} 个/秒`);
    }
    metrics.hidden = parts.length === 0;
    metrics.textContent = parts.join(" · ");
    const list = $id("queueList");
    const key = JSON.stringify(jobs.map(j => [j.id, j.state]));
    if (key === list.dataset.key) return;
    list.dataset.key = key;
    list.replaceChildren();
    for (const job of jobs) {
      const row = document.createElement("div");
      row.className = "dialog-actions";
      const name = document.createElement("span");
      const status = jobLabels[job.state] || (job.state === "queued" ? "排队中" : "运行中");
      const prefix = job.auto ? "自动巡检 · " : "";
      name.textContent = prefix + status + " · " + (job.kind === "index" ? job.folders.join("、") : jobKind(job));
      row.append(name);
      function actionButton(action, text) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "btn";
        button.textContent = text;
        button.onclick = async () => {
          button.disabled = true;
          try {
            await postJson("/api/jobs/control", { id: job.id, action });
          } catch (err) { showToast(err.message, true); }
          finally { button.disabled = false; schedulePoll(0); }
        };
        row.append(button);
      }
      if (job.state === "paused") actionButton("resume", "继续");
      if (["queued", "running"].includes(job.state)) actionButton("pause", "暂停");
      if (job.state !== "cancelling") actionButton("cancel", "取消");
      list.append(row);
    }
  }

  function schedulePoll(delay = 700) {
    clearTimeout(state.jobTimer);
    state.jobTimer = setTimeout(async () => {
      try {
        const data = await requestJson("/api/jobs/current");
        renderGpu(data.index_gpu);
        renderAutoIndex(data.auto_index);
        const previous = state.job;
        const job = data.job;
        state.job = job;
        renderJob(job);
        renderQueue(data.jobs || [], data.memory, job);
        followPeopleJob(job);
        if (isActive(job)) schedulePoll();
        if (previous && isActive(previous) &&
            (!isActive(job) || previous.id !== job.id || previous.state !== job.state)) {
          const finished = previous.id === job?.id ? job :
            (await requestJson(`/api/jobs/${previous.id}`)).job;
          if (finished?.state === "done") showToast(jobSummary(finished));
          if (finished?.state === "error") showToast(finished.error, true);
          await refreshStats();
          await loadPeople();
        }
      } catch (err) {
        showToast(err.message || String(err), true);
        if (err.status !== 401 && isActive(state.job)) schedulePoll(3000);
      }
    }, delay);
  }

  async function startIndex() {
    const field = $id("folderInput");
    const folders = field.value
      .split(/\r?\n/)
      .map((line) => line.trim().replace(/^"|"$/g, ""))
      .filter(Boolean);
    if (!folders.length) {
      showToast("请填写至少一个本机照片文件夹的完整路径。", true);
      field.focus();
      return;
    }

    $id("startIndexBtn").disabled = true;
    try {
      const data = await postJson("/api/index", { folders });
      try { localStorage.setItem("mediaking.lastFolders", folders.join("\n")); } catch (_err) { /* ignore */ }
      state.job = data.job;
      renderJob(data.job);
      schedulePoll(0);
    } catch (err) {
      $id("startIndexBtn").disabled = false;
      showToast(err.message || String(err), true);
      $id("jobPanel").hidden = false;
      $id("jobState").textContent = "无法开始索引";
      $id("jobDetail").textContent = err.message || String(err);
      $id("jobProgress").removeAttribute("value");
    }
  }

  async function quitApp() {
    const active = state.job && ACTIVE_STATES.has(state.job.state);
    const note = active
      ? "后台正在建立索引！直接关闭窗口或浏览器不会中断索引。\n\n确定要强制停止 MediaKing 后台服务吗？（下次启动可继续未完成的任务）"
      : (state.resident
        ? "确定要彻底退出 MediaKing 后台服务吗？（退出后手机远程访问和定时增量索引也会停止）"
        : "退出 MediaKing？");
    if (!window.confirm(note)) return;
    try {
      await postJson("/api/shutdown", { confirm: true, force: Boolean(active) });
      $id("exitScreen").hidden = false;
    } catch (err) {
      showToast(err.message || String(err), true);
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const btn = $id("uploadBtn");
    const oldLabel = btn.textContent;
    btn.disabled = true;
    let uploaded = 0;
    let duplicates = 0;
    let failed = 0;
    let lastJob = null;
    try {
      for (let i = 0; i < files.length; i++) {
        const f = files[i];
        btn.textContent = `导入中 ${i + 1}/${files.length}…`;
        const triggerIndex = i === files.length - 1 ? "1" : "0";
        const mtime = f.lastModified ? Math.floor(f.lastModified / 1000) : "";
        const qs = new URLSearchParams({ name: f.name, index: triggerIndex });
        if (mtime) qs.set("mtime", String(mtime));
        let res;
        try {
          res = await fetch(`/api/upload?${qs.toString()}`, {
            method: "POST",
            headers: {
              "Content-Type": "application/octet-stream",
              "X-MediaKing-Upload": "1",
            },
            body: f,
          });
        } catch (_err) {
          failed++;
          showToast(`导入 ${f.name} 失败：网络连接中断。`, true);
          continue;
        }
        let data = null;
        try { data = await res.json(); } catch (_err) { data = null; }
        if (res.status === 401) {
          showLoginScreen();
          return;
        }
        if (!res.ok) {
          failed++;
          const msg = (data && data.error && data.error.message) || `HTTP ${res.status}`;
          showToast(`导入 ${f.name} 失败：${msg}`, true);
          continue;
        }
        if (data && data.duplicate) duplicates++;
        else uploaded++;
        if (data && data.job) lastJob = data.job;
      }
      if (uploaded || duplicates) {
        const parts = [];
        if (uploaded) parts.push(`已保存到电脑 ${uploaded} 个文件`);
        if (duplicates) parts.push(`跳过 ${duplicates} 个重复文件`);
        if (failed) parts.push(`${failed} 个失败`);
        if (lastJob) parts.push("正在后台增量索引…");
        showToast(parts.join("，"), failed > 0);
      }
      if (lastJob) {
        state.job = lastJob;
        schedulePoll(0);
      } else {
        await refreshStats();
      }
    } finally {
      $id("uploadInput").value = "";
      btn.disabled = false;
      btn.textContent = oldLabel;
    }
  }

  async function saveAutoIndex() {
    const minutes = Number($id("autoIndexSelect").value || 0);
    try {
      const data = await postJson("/api/settings/auto-index", { minutes });
      renderGpu(data.index_gpu);
      renderAutoIndex(data.auto_index);
      showToast(minutes > 0 ? `已开启：每 ${minutes} 分钟自动增量索引` : "已关闭后台自动增量索引");
    } catch (err) {
      showToast(err.message || String(err), true);
    }
  }

  function renderRemoteSettings(info) {
    const box = $id("remoteAccessBox");
    if (!box || !info) return;
    box.hidden = false;
    $id("remoteEnableToggle").checked = Boolean(info.configured_remote || info.active_remote);
    const pwdInput = $id("remotePasswordInput");
    pwdInput.placeholder = info.has_password
      ? "已设置访问口令（留空保持不变，或输入新口令）"
      : "设置手机访问口令（开启必填）";
    const hint = $id("remoteUrlsHint");
    const parts = [];
    if (info.restart_required) {
      parts.push("已保存设置，请重启一次 MediaKing 以切换网络监听地址。");
    } else if (info.active_remote) {
      const urls = Array.isArray(info.lan_urls) ? info.lan_urls : [];
      parts.push(
        urls.length
          ? `手机浏览器可访问：${urls.join("  或  ")}`
          : `已监听 ${info.bind_host}:${info.port}，可在同一局域网或 Tailscale 网络通过电脑 IP 访问。`
      );
    } else {
      parts.push("当前仅限本机访问；勾选并设置口令后，手机浏览器可通过局域网或 Tailscale 同时访问。");
    }
    hint.textContent = parts.join(" ");
  }

  async function loadRemoteSettings() {
    if (state.remote) return;
    try {
      const info = await requestJson("/api/settings/remote");
      renderRemoteSettings(info);
    } catch (_err) {
      const box = $id("remoteAccessBox");
      if (box) box.hidden = true;
    }
  }

  async function saveRemoteSettings() {
    const remoteEnabled = Boolean($id("remoteEnableToggle").checked);
    const password = $id("remotePasswordInput").value;
    const btn = $id("saveRemoteBtn");
    btn.disabled = true;
    try {
      const info = await postJson("/api/settings/remote", {
        remote_enabled: remoteEnabled,
        password,
      });
      $id("remotePasswordInput").value = "";
      renderRemoteSettings(info);
      showToast(
        info.restart_required
          ? "已保存远程设置，重启 MediaKing 后生效。"
          : "远程访问设置已保存。"
      );
    } catch (err) {
      showToast(err.message || String(err), true);
    } finally {
      btn.disabled = false;
    }
  }

  async function handleLogin(ev) {
    ev.preventDefault();
    const pwd = $id("loginPassword").value;
    if (!pwd) return;
    const btn = $id("loginBtn");
    btn.disabled = true;
    try {
      await postJson("/api/login", { password: pwd });
      hideLoginScreen();
      await loadAppData();
    } catch (err) {
      const errEl = $id("loginError");
      errEl.textContent = err.message || "访问口令不正确";
      errEl.hidden = false;
      $id("loginPassword").select();
    } finally {
      btn.disabled = false;
    }
  }

  async function handleLogout() {
    try {
      await postJson("/api/logout", {});
    } catch (_err) { /* ignore */ }
    clearTimeout(state.jobTimer);
    showLoginScreen();
  }

  async function loadAppData() {
    try {
      await refreshStats();
      loadPeople();
    } catch (err) {
      if (err.status === 401) return;
      showToast(err.message || String(err), true);
    }

    const query = new URLSearchParams(location.search).get("q");
    if (query && state.stats && state.stats.total > 0) {
      $id("query").value = query;
      runSearch(query);
    }

    try {
      const data = await requestJson("/api/jobs/current");
      renderGpu(data.index_gpu);
      renderAutoIndex(data.auto_index);
      const job = data.job;
      if (isActive(job)) {
        state.job = job;
        renderQueue(data.jobs || [], data.memory, job);
        renderJob(job);
        if (job.kind !== "places") openIndexDialog(); // a short background job after an upgrade
        schedulePoll();
      }
    } catch (_err) { /* no job yet / server just started */ }
  }

  // ---------------------------------------------------------------- people
  const personLabel = (p) => p.name || "未命名";
  const faceUrl = (id) => `/api/face-thumb/${id}`;

  function faceImg(faceId) {
    const img = document.createElement("img");
    img.className = "face-img";
    img.loading = "lazy";
    img.alt = "";
    if (faceId) img.src = faceUrl(faceId);
    img.addEventListener("error", () => { img.style.visibility = "hidden"; }, { once: true });
    return img;
  }

  function personButton(p) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `person${p.name ? "" : " unnamed"}`;
    const name = document.createElement("span");
    name.className = "person-name";
    name.textContent = personLabel(p);
    const count = document.createElement("span");
    count.className = "person-count";
    count.textContent = `${p.count} 个`;
    btn.append(faceImg(p.cover), name, count);
    return btn;
  }

  // Correcting groups: every change goes through the server, which remembers how to undo it.
  /** Reload what is on screen after groups changed. */
  async function refreshPeople() {
    await loadPeople();
    if (state.showHidden) await loadRemoved();
    if (!$id("peopleDialog").open || !state.person) return;
    if (state.people.people.some((p) => p.id === state.person.id)) await openPerson(state.person.id);
    else showPeopleList();
  }

  function toastWithUndo(message, step) {
    showToast(message, false, step ? { label: "撤销", run: () => undoPeople(step) } : null);
  }

  async function undoPeople(step) {
    try {
      await postJson("/api/people/undo", { id: step.id });
      showToast(`已撤销：${step.label}`);
    } catch (err) { showToast(err.message, true); }
    await refreshPeople();
  }

  async function mergePeople(ids, into) {
    const known = new Map(state.people.people.map((p) => [p.id, p]));
    const target = known.get(into);
    const sources = ids.filter((id) => id !== into && known.has(id));
    if (!target || !sources.length) return;
    const names = [...new Set([target, ...sources.map((id) => known.get(id))].map((p) => p.name).filter(Boolean))];
    if (names.length > 1 && !window.confirm(
      `这几组的名字不同：${names.join("、")}。\n\n合并后都叫「${names[0]}」，确定是同一个人吗？`)) return;
    try {
      const { person } = await postJson("/api/people/merge", { ids: sources, into });
      state.peoplePicked.clear();
      const doubt = person.together
        ? `。注意：他们在 ${person.together} 个画面里同时出现过，可能不是同一个人` : "";
      await refreshPeople();
      toastWithUndo(`已合并到「${personLabel(person)}」${doubt}`, person.undo);
    } catch (err) {
      showToast(err.message, true);
      loadPeople();
    }
  }

  function mergePicked() {
    // The group with a name wins, then the biggest one: the server lists people in that order.
    const picked = state.people.people.filter((p) => state.peoplePicked.has(p.id))
      .sort((a, b) => Boolean(b.name) - Boolean(a.name) || b.count - a.count);
    if (picked.length > 1) mergePeople(picked.map((p) => p.id), picked[0].id);
  }

  async function hidePeople(ids, hidden) {
    try {
      const result = await postJson("/api/people/hide", { ids, hidden });
      state.peoplePicked.clear();
      await refreshPeople();
      toastWithUndo(hidden ? `已把 ${result.count} 组移到回收站` : `已恢复 ${result.count} 组`, result.undo);
    } catch (err) { showToast(err.message, true); }
  }

  /** Name a group; the same name as another group means the same person, after asking. */
  async function namePerson(id, name) {
    try {
      const { person } = await postJson("/api/people/update", { id, name });
      await loadPeople();
      toastWithUndo(name ? `已命名为「${name}」，现在可以直接搜索这个名字。` : "已清除姓名", person.undo);
      return true;
    } catch (err) {
      if (err.code !== "name_exists") { showToast(err.message, true); return false; }
      if (!window.confirm(`已经有一位「${name}」。是同一个人吗？\n\n确定后会把两组合并。`)) return false;
      try {
        const { person } = await postJson("/api/people/merge", { id, into: name });
        await loadPeople();
        toastWithUndo(`已合并到「${name}」`, person.undo);
        return true;
      } catch (e) { showToast(e.message, true); return false; }
    }
  }

  /** Ask for a name in a small window; resolves to null when cancelled. */
  function askName(title, value = "") {
    const dialog = $id("nameDialog");
    $id("nameTitle").textContent = title;
    $id("nameInput").value = value;
    dialog.returnValue = "";
    dialog.showModal();
    $id("nameInput").select();
    return new Promise((resolve) => {
      dialog.addEventListener("close", () => {
        resolve(dialog.returnValue === "ok" ? $id("nameInput").value.trim() : null);
      }, { once: true });
    });
  }

  function closeMenu() {
    const menu = $id("contextMenu");
    if (menu.hidden) return;
    if (menu.hidePopover) menu.hidePopover();
    menu.hidden = true;
  }

  /** ``items`` is a list of ``[label, action]``. */
  function openMenu(ev, items) {
    ev.preventDefault();
    closeMenu();
    const menu = $id("contextMenu");
    intoTopWindow(menu);
    menu.replaceChildren(...items.map(([label, run]) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("role", "menuitem");
      btn.textContent = label;
      btn.addEventListener("click", () => { closeMenu(); run(); });
      return btn;
    }));
    menu.hidden = false;
    menu.dataset.opened = String(performance.now());
    if (menu.showPopover) menu.showPopover();
    menu.style.left = `${Math.max(8, Math.min(ev.clientX, window.innerWidth - menu.offsetWidth - 8))}px`;
    menu.style.top = `${Math.max(8, Math.min(ev.clientY, window.innerHeight - menu.offsetHeight - 8))}px`;
    menu.firstChild.focus({ preventScroll: true });
  }

  function bindMenu() {
    const menu = $id("contextMenu");
    document.addEventListener("pointerdown", (ev) => { if (!menu.contains(ev.target)) closeMenu(); }, true);
    document.addEventListener("scroll", () => {     // the end of an earlier scroll does not count
      if (performance.now() - Number(menu.dataset.opened) > 250) closeMenu();
    }, true);
    window.addEventListener("blur", closeMenu);
    document.addEventListener("keydown", (ev) => {
      if (menu.hidden) return;
      if (ev.key === "Escape" || ev.key === "Tab") {
        ev.preventDefault();                // only the menu, not the window below it
        ev.stopPropagation();
        closeMenu();
      } else if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
        ev.preventDefault();
        ev.stopPropagation();
        const all = [...menu.children];
        const step = ev.key === "ArrowDown" ? 1 : -1;
        all[(all.indexOf(document.activeElement) + step + all.length) % all.length].focus();
      }
    }, true);
  }

  function personMenu(ev, p) {
    const picked = [...state.peoplePicked];
    if (picked.length > 1 && state.peoplePicked.has(p.id)) {
      openMenu(ev, [
        [`把这 ${picked.length} 组合并为一人`, mergePicked],
        [state.showHidden ? "恢复所选" : "移到回收站", () => hidePeople(picked, !state.showHidden)],
        ["取消选择", () => { state.peoplePicked.clear(); renderPeople(); }],
      ]);
      return;
    }
    openMenu(ev, [
      [p.name ? "重新命名…" : "命名…", async () => {
        const name = await askName("这是谁？", p.name || "");
        if (name !== null && name !== (p.name || "")) namePerson(p.id, name);
      }],
      ["查看照片", () => openPeopleDialog(p.id)],
      [p.hidden ? "恢复" : "移到回收站", () => hidePeople([p.id], !p.hidden)],
    ]);
  }

  /** Right click for a menu; with a mouse, drag onto somebody else to merge. */
  function makePersonActive(btn, p) {
    btn.addEventListener("contextmenu", (ev) => personMenu(ev, p));
    if (!window.matchMedia("(pointer: fine)").matches) return;
    btn.draggable = true;
    btn.querySelector("img").draggable = false;
    btn.addEventListener("dragstart", (ev) => {
      state.dragPeople = state.peoplePicked.has(p.id) ? [...state.peoplePicked] : [p.id];
      ev.dataTransfer.effectAllowed = "move";
      ev.dataTransfer.setData("text/plain", personLabel(p));
      btn.classList.add("dragging");
    });
    btn.addEventListener("dragend", () => {
      state.dragPeople = null;
      btn.classList.remove("dragging");
    });
    const accepts = () => state.dragPeople && !(state.dragPeople.length === 1 && state.dragPeople[0] === p.id);
    btn.addEventListener("dragover", (ev) => {
      if (!accepts()) return;
      ev.preventDefault();
      btn.classList.add("drop-target");
    });
    btn.addEventListener("dragleave", (ev) => {
      if (!btn.contains(ev.relatedTarget)) btn.classList.remove("drop-target");
    });
    btn.addEventListener("drop", (ev) => {
      if (!accepts()) return;
      ev.preventDefault();
      btn.classList.remove("drop-target");
      const ids = state.dragPeople;
      state.dragPeople = null;
      mergePeople(ids, p.id);
    });
  }

  function personCard(p) {
    const card = document.createElement("div");
    card.className = `person-card${state.peoplePicked.has(p.id) ? " picked" : ""}`;
    const btn = personButton(p);
    btn.addEventListener("click", () => openPerson(p.id));
    makePersonActive(btn, p);
    const pick = document.createElement("input");
    pick.type = "checkbox";
    pick.checked = state.peoplePicked.has(p.id);
    pick.setAttribute("aria-label", `选择 ${personLabel(p)}，${p.count} 个`);
    pick.addEventListener("change", () => {
      if (pick.checked) state.peoplePicked.add(p.id);
      else state.peoplePicked.delete(p.id);
      card.classList.toggle("picked", pick.checked);
      renderPeoplePick();
    });
    card.append(btn, pick);
    return card;
  }

  function renderPeoplePick() {
    const n = state.peoplePicked.size;
    $id("peoplePick").hidden = !n;
    $id("peoplePickCount").textContent = `已选 ${n} 组`;
    $id("pickMergeBtn").disabled = n < 2;
    $id("pickHideBtn").textContent = state.showHidden ? "恢复" : "移到回收站";
  }

  async function loadPeople() {
    try {
      state.people = await requestJson("/api/people");
    } catch (err) {
      if (err.status !== 401) showToast(err.message, true);
      return;
    }
    renderPeople();
  }

  const STRIP_PEOPLE = 10;            // on the home page; the 「人物」 window has everybody
  function renderPeople() {
    const data = state.people;
    if (!data) return;
    const visible = data.people.filter((p) => !p.hidden && p.count);
    const hidden = data.people.filter((p) => p.hidden);
    if (!hidden.length && !data.removed) state.showHidden = false;      // the recycle bin is empty again

    const names = $id("peopleNames");
    names.replaceChildren(...data.people.filter((p) => p.name).map((p) => {
      const opt = document.createElement("option");
      opt.value = p.name;
      return opt;
    }));

    // Named people come first, then the unnamed groups seen most often.
    const named = visible.filter((p) => p.name);
    $id("namedOnlyLabel").hidden = !named.length;
    const inStrip = named.length && $id("namedOnly").checked ? named : visible.slice(0, STRIP_PEOPLE);
    const strip = $id("peopleStrip");
    strip.hidden = !visible.length;
    strip.replaceChildren(...inStrip.map((p) => {
      const btn = personButton(p);
      btn.title = p.name ? `搜索 ${p.name}` : "点击命名";
      makePersonActive(btn, p);
      btn.addEventListener("click", () => {
        if (!p.name) { openPeopleDialog(p.id); return; }
        $id("query").value = p.name;
        runSearch(p.name);
      });
      return btn;
    }));

    $id("peopleLead").textContent = state.showHidden ? "移走的人物和人脸都在这里，可以随时恢复。照片不受影响。" : data.enabled
      ? "点开一个人物并命名，之后就能搜索「妈妈在海边」这样的句子。"
      : "在本机找出照片和视频里的人，按人分组。人脸数据只存在这台电脑的索引里，不会上传，可随时清除。";
    const scan = $id("scanPeopleBtn");
    const running = isActive(state.job) && state.job.kind === "faces";
    scan.hidden = data.enabled && !data.pending && !running;
    scan.disabled = !data.available || running;
    scan.textContent = running ? "识别中…" : (data.enabled ? `识别剩余 ${data.pending} 个文件` : "开始识别人物");
    if (!running) {
      let status = "";
      if (!data.available) status = "缺少 onnxruntime，请重新安装依赖。";
      else if (!data.enabled && !data.models_ready) status = "首次需要联网下载约 39 MB 的人脸模型。";
      else if (data.enabled && !data.pending && !visible.length) {
        status = "没有找到出现 3 次以上的人物。打开照片后，也可以在下方直接给人脸命名。";
      }
      $id("peopleStatus").textContent = status;
    }

    const shown = state.showHidden ? hidden : data.people.filter((p) => !p.hidden);
    const grid = $id("peopleGrid");
    const there = new Set(shown.map((p) => p.id));
    state.peoplePicked.forEach((id) => { if (!there.has(id)) state.peoplePicked.delete(id); });
    if (!state.dragPeople) grid.replaceChildren(...shown.slice(0, state.peopleShown).map(personCard));
    renderPeoplePick();
    const undo = $id("undoPeopleBtn");
    undo.hidden = !data.undo;
    undo.textContent = data.undo ? `撤销：${data.undo.label}` : "";
    const more = $id("morePeopleBtn");
    more.hidden = shown.length <= state.peopleShown;
    more.textContent = `显示更多（还有 ${shown.length - state.peopleShown} 个）`;
    const toggle = $id("showHiddenBtn");
    toggle.hidden = !hidden.length && !data.removed && !state.showHidden;
    toggle.textContent = state.showHidden ? "← 返回全部人物"
      : `回收站（${[hidden.length && `${hidden.length} 组`, data.removed && `${data.removed} 张人脸`].filter(Boolean).join("，")}）`;
    if (!state.person) showListTitle();
    renderRemoved();
    $id("clearPeopleBtn").hidden = !data.enabled || state.remote;
  }

  function followPeopleJob(job) {
    if (!job || job.kind !== "faces" || !isActive(job)) return;
    const p = job.progress || {};
    let text = "等待开始…";
    if (job.state === "paused") text = "已暂停，可在「相册与索引」里继续。";
    else if (p.stage === "face_model") {
      text = `正在下载人脸模型 ${p.total ? Math.round((p.done / p.total) * 100) : 0}%`;
    } else if (p.stage === "faces") {
      text = `已处理 ${p.done} / ${p.total}，找到 ${p.faces} 张人脸。可以关闭窗口，识别会在后台继续。`;
    }
    $id("peopleStatus").textContent = text;
    // The server regroups after 300, 600, 1200 … files, so refresh the grid at the same pace.
    const step = Math.floor(Math.log2(Math.max(1, (p.done || 0) / 300)) + ((p.done || 0) >= 300 ? 1 : 0));
    if (step !== state.peopleStep) {
      state.peopleStep = step;
      loadPeople();
    }
  }

  function openPeopleDialog(personId = null) {
    const dialog = $id("peopleDialog");
    if (!dialog.open) dialog.showModal();
    showPeopleList();
    if (personId) openPerson(personId);
    else loadPeople();
  }

  function showPersonTitle() {
    $id("peopleTitle").textContent = `${personLabel(state.person)} · ${state.person.total} 个照片和视频`;
  }

  function showListTitle() {
    $id("peopleTitle").textContent = state.showHidden ? "人物回收站" : "人物";
  }

  function showPeopleList() {
    state.person = null;
    showListTitle();
    $id("peopleLead").hidden = false;
    $id("personView").hidden = true;
    $id("peopleList").hidden = false;
  }

  async function openPerson(id, offset = 0) {
    const more = $id("personMoreBtn");
    if (offset && more.disabled) return;
    const request = {};
    state.personRequest = request;
    more.disabled = true;
    let data;
    try {
      data = await requestJson(`/api/people/${id}?offset=${offset}&limit=60`);
      if (state.personRequest !== request) return;      // another person was opened meanwhile
      more.disabled = false;
    } catch (err) {
      if (state.personRequest !== request) return;
      more.disabled = false;
      showToast(err.message, true);
      if (err.status === 404) { showPeopleList(); loadPeople(); }
      return;
    }
    if (!offset) {
      state.personHits = [];
      state.personPicked.clear();
      $id("personMedia").replaceChildren();
      $id("personName").value = data.person.name || "";
      $id("moveName").value = "";
      const summary = state.people && state.people.people.find((p) => p.id === id);
      const cover = (summary && summary.cover) || (data.hits[0] && data.hits[0].face_id);
      $id("personCover").style.visibility = cover ? "" : "hidden";
      if (cover) $id("personCover").src = faceUrl(cover);
      $id("personHideBtn").textContent = data.person.hidden ? "恢复" : "移到回收站";
    }
    state.person = { ...data.person, next: data.next_offset, total: data.total };
    showPersonTitle();
    $id("peopleLead").hidden = true;
    $id("peopleList").hidden = true;
    $id("personView").hidden = false;
    $id("personMoreBtn").hidden = !data.has_more;
    const start = state.personHits.length;
    state.personHits = state.personHits.concat(data.hits);
    $id("personMedia").append(...data.hits.map((hit, i) => buildPersonTile(hit, start + i)));
    updatePicked();
  }

  /** A photo with the face in question; ``picked`` holds the ticked face ids. */
  function buildFaceTile(hit, { label, picked, onPick, onOpen, onMenu }) {
    const tile = document.createElement("div");
    tile.className = "person-tile";
    const open = document.createElement("button");
    open.type = "button";
    open.className = "person-open";
    open.title = `${hit.name} · ${fmtDateTime(hit.taken_at)}`;
    open.setAttribute("aria-label", `查看 ${hit.name}`);
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = "";
    img.src = `/api/thumb/${hit.id}?size=320${hit.best_t !== null ? `&t=${hit.best_t}` : ""}`;
    open.append(img, faceImg(hit.face_id));
    open.addEventListener("click", onOpen);
    open.addEventListener("contextmenu", onMenu);
    const pick = document.createElement("input");
    pick.type = "checkbox";
    pick.setAttribute("aria-label", label);
    pick.checked = picked.has(hit.face_id);
    pick.addEventListener("change", () => {
      if (pick.checked) picked.add(hit.face_id);
      else picked.delete(hit.face_id);
      onPick();
    });
    tile.append(open, pick);
    return tile;
  }

  function buildPersonTile(hit, index) {
    return buildFaceTile(hit, {
      label: `${hit.name} 不是此人`,
      picked: state.personPicked,
      onPick: updatePicked,
      onOpen: () => openGallery("person", index),
      onMenu: (ev) => tileMenu(ev, hit, index),
    });
  }

  // The recycle bin: hidden groups are shown by the people grid, single faces here below it.
  async function loadRemoved(offset = 0) {
    const bin = state.removed;
    const more = $id("removedMoreBtn");
    if (offset && more.disabled) return;
    const request = {};
    bin.request = request;
    more.disabled = true;
    try {
      const data = await requestJson(`/api/people/removed?offset=${offset}&limit=60`);
      if (bin.request !== request) return;
      const start = offset ? bin.hits.length : 0;
      bin.hits = offset ? bin.hits.concat(data.hits) : data.hits;
      bin.next = data.next_offset;
      if (!offset) {
        bin.picked.clear();
        $id("removedGrid").replaceChildren();
      }
      $id("removedGrid").append(...data.hits.map((hit, i) => buildRemovedTile(hit, start + i)));
      renderRemoved();
    } catch (err) {
      if (bin.request === request) showToast(err.message, true);
    } finally {
      if (bin.request === request) more.disabled = false;
    }
  }

  function buildRemovedTile(hit, index) {
    const bin = state.removed;
    const tile = buildFaceTile(hit, {
      label: `选择 ${hit.name} 里的这张人脸`,
      picked: bin.picked,
      onPick: renderRemoved,
      onOpen: () => openGallery("removed", index),
      onMenu: (ev) => {
        const faces = bin.picked.has(hit.face_id) ? [...bin.picked] : [hit.face_id];
        const many = faces.length > 1 ? `所选 ${faces.length} 张` : "";
        const items = [
          [`${many}其实是…`, () => nameRemoved(faces)],
          ["看大图", () => openGallery("removed", index)],
        ];
        if (faces.length > 1 || hit.from) items.unshift([`${many}恢复到原来的人物`, () => putBack(faces)]);
        openMenu(ev, items);
      },
    });
    const from = document.createElement("span");
    from.className = "person-from";
    from.textContent = hit.from ? `原来在「${hit.from}」` : "原来的分组已不在";
    tile.append(from);
    return tile;
  }

  function renderRemoved() {
    const bin = state.removed;
    const total = state.people ? state.people.removed : 0;
    const n = bin.picked.size;
    $id("removedFaces").hidden = !state.showHidden || !total;
    $id("removedTitle").textContent = `移走的人脸 · ${total} 张`;
    $id("removedHint").textContent = n ? `已选 ${n} 张：` : "勾选后可以恢复，或者告诉程序其实是谁。";
    $id("removedActions").hidden = !n;
    $id("removedMoreBtn").hidden = bin.next === null;
  }

  async function putBack(faceIds) {
    try {
      const result = await postJson("/api/faces/restore", { face_ids: faceIds });
      await refreshPeople();
      toastWithUndo(`已恢复 ${result.restored.length} 张` + (result.left
        ? `，另有 ${result.left} 张原来的分组已不在，请用「其实是…」给出姓名` : ""), result.undo);
    } catch (err) { showToast(err.message, true); }
  }

  async function nameRemoved(faceIds) {
    const name = await askName("其实是谁？");
    if (!name) return;
    try {
      const result = await postJson("/api/faces/assign", { face_ids: faceIds, name });
      await refreshPeople();
      toastWithUndo(`已移到「${name}」`, result.undo);
    } catch (err) { showToast(err.message, true); }
  }

  function updatePicked() {
    const n = state.personPicked.size;
    $id("personMove").hidden = !n;
    $id("personHint").textContent = n
      ? `已选 ${n} 个，移到：`
      : "认错了？勾选不是此人的照片，再选择移到哪里。";
  }

  async function savePersonName(ev) {
    ev.preventDefault();
    if (await namePerson(state.person.id, $id("personName").value.trim())) showPeopleList();
  }

  /** Take faces away from the person on screen without losing the place in a long list. */
  async function moveFaces(faceIds, body, message) {
    try {
      const result = await assignFaces(faceIds, body);
      const gone = new Set(faceIds);
      const left = state.personHits.filter((hit) => !gone.has(hit.face_id));
      const removed = state.personHits.length - left.length;
      state.personPicked.clear();
      if (!state.people.people.some((p) => p.id === state.person.id)) {
        showPeopleList();
      } else if (result.person_id === state.person.id) {
        openPerson(state.person.id);
      } else {
        state.personHits = left;
        state.person.total -= removed;
        if (state.person.next) state.person.next -= removed;
        $id("personMedia").replaceChildren(...left.map(buildPersonTile));
        showPersonTitle();
        updatePicked();
      }
      toastWithUndo(message, result.undo);
    } catch (err) { showToast(err.message, true); }
  }

  function tileMenu(ev, hit, index) {
    const faces = state.personPicked.has(hit.face_id) ? [...state.personPicked] : [hit.face_id];
    const many = faces.length > 1 ? `所选 ${faces.length} 张` : "";
    openMenu(ev, [
      [`${many}不是此人，移到回收站`, () => moveFaces(faces, { ignore: true }, `已把 ${faces.length} 张移到回收站`)],
      [`${many}其实是…`, async () => {
        const name = await askName("其实是谁？");
        if (name) moveFaces(faces, { name }, `已移到「${name}」`);
      }],
      ["看大图", () => openGallery("person", index)],
    ]);
  }

  async function assignFaces(faceIds, body) {
    const result = await postJson("/api/faces/assign", { face_ids: faceIds, ...body });
    await loadPeople();
    if (state.showHidden) loadRemoved();
    return result;
  }

  async function renderGalleryFolder(hit) {
    const row = $id("galleryFolder");
    row.dataset.media = String(hit.id);
    row.hidden = true;
    let location = null;
    try {
      location = await requestJson(`/api/location/${hit.id}`);
    } catch (_err) { /* the photo itself is still useful */ }
    if (!location || row.dataset.media !== String(hit.id)) return; // moved on to another photo
    $id("galleryFolderPath").textContent = location.folder;
    $id("galleryFolderOpen").hidden = state.remote;   // a phone cannot open a folder on the computer
    row.hidden = false;
  }

  async function openGalleryFolder() {
    const shown = $id("galleryFolderPath");
    const media = $id("galleryFolder").dataset.media;
    let note = "";
    try {
      const result = await postJson("/api/location/open", { id: Number(media) });
      if (!result.found) note = "（文件已不在这里）";
    } catch (err) {
      note = `（${err.message}）`;
    }
    if ($id("galleryFolder").dataset.media !== media) return; // moved on to another photo
    // A toast would be hidden behind the open viewer.
    if (note && !shown.textContent.endsWith(note)) shown.textContent += note;
  }

  async function renderGalleryFaces(hit) {
    const bar = $id("galleryFaces");
    bar.dataset.media = String(hit.id);
    if (!state.people || !state.people.faces || hit.kind === "audio") {
      bar.hidden = true;
      return;
    }
    let faces = [];
    try {
      faces = (await requestJson(`/api/media-faces/${hit.id}`)).faces;
    } catch (_err) { /* the photo itself is still useful */ }
    if (bar.dataset.media !== String(hit.id)) return; // moved on to another photo
    bar.hidden = !faces.length;
    bar.replaceChildren(...faces.map((face) => {
      const chip = document.createElement("form");
      chip.className = "face-chip";
      const input = document.createElement("input");
      input.type = "text";
      input.maxLength = 40;
      input.value = face.name || "";
      input.placeholder = "这是谁？";
      input.setAttribute("list", "peopleNames");
      input.setAttribute("aria-label", "此人的姓名");
      const save = document.createElement("button");
      save.type = "submit";
      save.className = "btn btn-primary btn-sm";
      save.textContent = "保存";
      save.hidden = true;
      input.addEventListener("input", () => {
        save.hidden = !input.value.trim() || input.value.trim() === (face.name || "");
      });
      chip.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const name = input.value.trim();
        if (!name || name === face.name) return;
        try {
          // Naming a face in an unnamed group names the whole group; otherwise fix this one face.
          const known = state.people.people.some((p) => p.name && p.name.toLowerCase() === name.toLowerCase());
          if (face.person_id && !face.name) {
            await postJson(known ? "/api/people/merge" : "/api/people/update",
              known ? { id: face.person_id, into: name } : { id: face.person_id, name });
            await loadPeople();
          } else {
            await assignFaces([face.id], { name });
          }
          showToast(`已标记为「${name}」`);
          renderGalleryFaces(hit);
        } catch (err) { showToast(err.message, true); }
      });
      chip.append(faceImg(face.id), input, save);
      return chip;
    }));
  }

  function bindPeopleEvents() {
    const dialog = $id("peopleDialog");
    $id("openPeopleBtn").addEventListener("click", () => openPeopleDialog());
    $id("closePeopleBtn").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (ev) => { if (ev.target === dialog) dialog.close(); });
    $id("scanPeopleBtn").addEventListener("click", async () => {
      try {
        state.job = (await postJson("/api/people/scan", {})).job;
        renderPeople();
        followPeopleJob(state.job);
        schedulePoll(0);
      } catch (err) { showToast(err.message, true); }
    });
    $id("morePeopleBtn").addEventListener("click", () => { state.peopleShown += 60; renderPeople(); });
    $id("showHiddenBtn").addEventListener("click", () => {
      state.showHidden = !state.showHidden;
      state.peoplePicked.clear();
      renderPeople();
      if (state.showHidden) loadRemoved();
    });
    $id("clearPeopleBtn").addEventListener("click", async () => {
      if (!window.confirm("清除全部人脸数据、分组和姓名？\n\n照片和其他索引不受影响，但命名需要重新做。")) return;
      try {
        await postJson("/api/people/clear", {});
        showToast("人物数据已清除，识别已关闭。");
        await loadPeople();
      } catch (err) { showToast(err.message, true); }
    });
    $id("personBackBtn").addEventListener("click", () => { showPeopleList(); loadPeople(); });
    $id("personForm").addEventListener("submit", savePersonName);
    $id("personMoreBtn").addEventListener("click", () => openPerson(state.person.id, state.person.next));
    $id("personHideBtn").addEventListener("click", async () => {
      const { id, hidden } = state.person;
      showPeopleList();
      await hidePeople([id], !hidden);
    });
    $id("moveBtn").addEventListener("click", () => {
      const name = $id("moveName").value.trim();
      const n = state.personPicked.size;
      moveFaces([...state.personPicked], name ? { name } : { ignore: true },
        name ? `已移到「${name}」` : `已把 ${n} 张移到回收站`);
    });
    $id("removedMoreBtn").addEventListener("click", () => loadRemoved(state.removed.next));
    $id("removedBackBtn").addEventListener("click", () => putBack([...state.removed.picked]));
    $id("removedNameBtn").addEventListener("click", () => nameRemoved([...state.removed.picked]));
    $id("removedClearBtn").addEventListener("click", () => {
      state.removed.picked.clear();
      document.querySelectorAll("#removedGrid input").forEach((box) => { box.checked = false; });
      renderRemoved();
    });
    $id("pickMergeBtn").addEventListener("click", mergePicked);
    $id("pickHideBtn").addEventListener("click", () => hidePeople([...state.peoplePicked], !state.showHidden));
    $id("pickClearBtn").addEventListener("click", () => { state.peoplePicked.clear(); renderPeople(); });
    $id("undoPeopleBtn").addEventListener("click", () => { if (state.people.undo) undoPeople(state.people.undo); });
    $id("nameForm").addEventListener("submit", (ev) => { ev.preventDefault(); $id("nameDialog").close("ok"); });
    $id("nameCancelBtn").addEventListener("click", () => $id("nameDialog").close());
    bindMenu();
  }

  // ---------------------------------------------------------------- places
  function placesRow(label, count, max, onClick) {
    const row = document.createElement(onClick ? "button" : "div");
    row.className = "places-row";
    if (onClick) {
      row.type = "button";
      row.addEventListener("click", onClick);
    }
    const bar = document.createElement("span");
    bar.className = "places-bar";
    bar.style.width = `${Math.max(1, (count / max) * 100)}%`;
    const name = document.createElement("span");
    name.className = "places-name";
    name.textContent = label;
    name.title = label;
    const num = document.createElement("span");
    num.className = "places-count";
    num.textContent = count.toLocaleString();
    row.append(bar, name, num);
    return row;
  }

  function renderPlaces(tab = "regions") {
    const data = state.places;
    document.querySelectorAll("[data-places-tab]").forEach((b) => {
      b.classList.toggle("active", b.dataset.placesTab === tab);
    });
    const body = $id("placesBody");
    body.scrollTop = 0;
    if (!data) { body.replaceChildren(); return; }
    if (tab === "rows") {
      const table = document.createElement("table");
      table.className = "places-table";
      const line = (cells, tag) => {
        const tr = document.createElement("tr");
        tr.append(...cells.map((c) => {
          const cell = document.createElement(tag);
          cell.textContent = c ?? "";
          return cell;
        }));
        return tr;
      };
      table.append(line(data.header, "th"), ...data.rows.map((row) => line(row, "td")));
      body.replaceChildren(table);
      return;
    }
    let items;
    if (tab === "regions") {
      items = data.regions.map((r) => {
        const same = (a, b) => a && b && a.replace(/市$/, "") === b.replace(/市$/, "");
        const parts = [same(r.province, r.city) ? null : r.province, r.city, same(r.city, r.district) ? null : r.district]
          .filter(Boolean);
        const label = `${parts.join(" · ")}${r.near ? "附近" : ""}${r.country && r.country !== "中国" && r.country !== (r.province || r.city) && !["香港", "澳门", "台湾"].includes(r.country) ? `（${r.country}）` : ""}`;
        const query = [...new Set([r.city, r.district].filter(Boolean))].join(" ");
        return [label, r.count, () => {
          $id("placesDialog").close();
          $id("query").value = query;
          runSearch(query);
        }];
      });
    } else if (tab === "months") {
      items = data.months.map((m) => [m.month, m.count, null]);
    } else {
      items = data.folders.map((f) => [f.path, f.count, null]);
    }
    const max = Math.max(1, ...items.map((i) => i[1]));
    body.replaceChildren(...items.slice(0, 500).map(([label, count, go]) => placesRow(label, count, max, go)));
    if (!items.length) body.textContent = "还没有带地点的照片。";
    if (items.length > 500) {
      const note = document.createElement("p");
      note.className = "muted";
      note.textContent = `只显示前 500 项，导出的 Excel 包含全部 ${items.length} 项。`;
      body.append(note);
    }
  }

  async function openPlacesDialog() {
    const dialog = $id("placesDialog");
    if (!dialog.open) dialog.showModal();
    try {
      state.places = await requestJson("/api/places");
      const d = state.places;
      let lead = `共 ${d.total.toLocaleString()} 个照片和视频，${d.with_place.toLocaleString()} 个有地点。点一个地区可以直接搜索。`;
      if (d.pending) lead += ` 还有 ${d.pending.toLocaleString()} 个正在整理或原文件不在，稍后再看会更完整。`;
      if (d.altitude_pending) lead += ` 还有 ${d.altitude_pending.toLocaleString()} 个的海拔正在补读或原文件不在。`;
      $id("placesLead").textContent = lead;
      renderPlaces("regions");
    } catch (err) {
      $id("placesLead").textContent = err.message;
    }
  }

  function bindPlacesEvents() {
    const dialog = $id("placesDialog");
    $id("openPlacesBtn").addEventListener("click", openPlacesDialog);
    $id("closePlacesBtn").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (ev) => { if (ev.target === dialog) dialog.close(); });
    document.querySelectorAll("[data-places-tab]").forEach((b) => {
      b.addEventListener("click", () => renderPlaces(b.dataset.placesTab));
    });
    $id("placesLocated").addEventListener("change", (ev) => {
      $id("placesExport").href = `/api/places/export.xlsx?located=${ev.target.checked ? 1 : 0}`;
    });
    $id("placesExport").addEventListener("click", (ev) => exportFile(ev, "places"));
    $id("diagnosticsLink").addEventListener("click", (ev) => exportFile(ev, "diagnostics"));
    $id("savedCloseBtn").addEventListener("click", () => $id("savedDialog").close());
    $id("savedOpenBtn").addEventListener("click", async () => {
      try {
        await postJson(state.reveal, {});
      } catch (err) {
        $id("savedText").textContent = err.message;
      }
    });
  }

  // ---------------------------------------------------------------- backup and restore of the index
  /** Run one step that may take minutes; its buttons rest and ``status`` says what is going on. */
  async function backupStep(status, text, buttons, step) {
    buttons.forEach((b) => { b.disabled = true; });
    status.textContent = text;
    try {
      return await step();
    } catch (err) {
      showToast(err.message, true);
      return null;
    } finally {
      buttons.forEach((b) => { b.disabled = false; });
      status.textContent = "";
    }
  }

  const backupButtons = () => [$id("backupBtn"), ...document.querySelectorAll("[data-restore]")];

  async function saveBackup() {
    const result = await backupStep($id("backupStatus"), "选好文件夹后开始备份，索引大时需要几分钟…", backupButtons(),
      () => postJson("/api/backup/save", {}));
    if (result && result.saved) {
      showSaved("已备份", `已保存到：${result.path}（${Math.ceil(result.bytes / 1048576).toLocaleString()} MB）。里面有人物姓名、人脸数据、文件位置和识别出的文字，请妥善保管。`,
        true, "/api/backup/reveal");
    }
  }

  async function openBackup() {
    const info = await backupStep($id("backupStatus"), "选好文件后开始检查备份…", backupButtons(),
      () => postJson("/api/backup/open", {}));
    if (info && info.opened) {
      renderRestore(info);
      $id("restoreDialog").showModal();
    }
  }

  function renderRestore(info) {
    const n = (v) => Number(v).toLocaleString();
    $id("restoreSummary").textContent = `${info.name} · ${info.saved_at.replace("T", " ")} · ${n(info.photos)} 张照片，`
      + `${n(info.videos)} 个视频，${n(info.audios)} 个音频，${n(info.people)} 位已命名人物`;
    $id("restoreReplaces").textContent = info.replaces
      ? `现在的索引（${n(info.replaces)} 个文件）会被替换，替换前会自动留一份。照片不受影响。` : "照片不受影响。";
    const missing = info.folders.filter((f) => !f.found).length;
    $id("restoreFolders").replaceChildren(...info.folders.map((folder, index) => {
      const row = document.createElement("div");
      row.className = `restore-folder${folder.found ? "" : " missing"}`;
      const text = document.createElement("div");
      text.textContent = folder.now === folder.path ? folder.path : `${folder.path} → ${folder.now}`;
      const note = document.createElement("span");
      note.className = "muted";
      note.textContent = `${n(folder.count)} 个文件 · ` + (folder.found
        ? `已找到（抽查 ${folder.checked} 个，在 ${folder.found} 个）` : "没有找到：换了盘符或文件夹，请指定新位置");
      text.append(note);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-ghost btn-sm";
      btn.textContent = "指定新位置…";
      btn.addEventListener("click", async () => {
        const buttons = [...$id("restoreDialog").querySelectorAll("button")];
        const next = await backupStep($id("restoreStatus"), "请在弹出的窗口里选择文件夹…", buttons,
          () => postJson("/api/backup/locate", { folder: index }));
        if (next) renderRestore(next);
      });
      row.append(text, btn);
      return row;
    }));
    $id("restoreHint").textContent = missing
      ? `有 ${missing} 个文件夹没有找到。移动硬盘请先接上再重新选择备份；直接恢复也可以，但这些照片会打不开。` : "";
    $id("restoreBtn").textContent = missing ? "仍然恢复" : "恢复";
  }

  async function restoreBackup() {
    const buttons = [...$id("restoreDialog").querySelectorAll("button")];
    const result = await backupStep($id("restoreStatus"), "正在恢复，请不要关闭程序…", buttons,
      () => postJson("/api/backup/restore", {}));
    if (!result) return;
    try {
      sessionStorage.setItem("mediaking.notice", `已恢复 ${Number(result.total).toLocaleString()} 个文件的索引。`
        + (result.kept ? `原来的索引留在 ${result.kept}` : ""));
    } catch (_err) { /* ignore */ }
    window.location.reload();       // everything on screen belongs to the index before
  }

  function bindBackupEvents() {
    $id("backupBtn").addEventListener("click", saveBackup);
    document.querySelectorAll("[data-restore]").forEach((b) => b.addEventListener("click", openBackup));
    $id("restoreBtn").addEventListener("click", restoreBackup);
    $id("restoreCancelBtn").addEventListener("click", () => $id("restoreDialog").close());
    $id("restoreDialog").addEventListener("cancel", (ev) => { if ($id("restoreBtn").disabled) ev.preventDefault(); });
    $id("restoreDialog").addEventListener("close", () => { postJson("/api/backup/cancel", {}).catch(() => {}); });
    try {
      const notice = sessionStorage.getItem("mediaking.notice");
      sessionStorage.removeItem("mediaking.notice");
      if (notice) showToast(notice);
    } catch (_err) { /* ignore */ }
  }

  // ---------------------------------------------------------------- loading more while scrolling
  /** Press ``button`` when it scrolls into reach. It stays a normal button: for the keyboard, and
   *  for another try after an error, because a round that added nothing does not repeat itself. */
  function loadWhenReached(button, list) {
    if (!("IntersectionObserver" in window)) return;
    const root = button.closest("dialog");
    const observer = new IntersectionObserver(async (entries) => {
      if (!entries[entries.length - 1].isIntersecting || button.disabled) return;
      const before = list.childElementCount;
      button.click();
      do {
        await new Promise((resolve) => setTimeout(resolve, 60));
      } while (button.disabled);
      if (list.childElementCount === before) return;
      observer.unobserve(button);           // still in reach on a tall screen? then once more
      observer.observe(button);
    }, { root, rootMargin: "0px 0px 700px 0px" });
    observer.observe(button);
  }

  function bindAutoLoading() {
    loadWhenReached($id("loadMoreBtn"), $id("results"));
    loadWhenReached($id("personMoreBtn"), $id("personMedia"));
    loadWhenReached($id("morePeopleBtn"), $id("peopleGrid"));
    loadWhenReached($id("removedMoreBtn"), $id("removedGrid"));
    loadWhenReached($id("moreExcludedBtn"), $id("excludedGrid"));
  }

  // ---------------------------------------------------------------- saving exports
  // The app window saves through its own dialog, so "open folder" opens the folder that was chosen.
  // A normal browser downloads the link as usual.
  const IN_APP_WINDOW = new URLSearchParams(location.search).get("app") === "window";

  function showSaved(title, text, canOpen, reveal = "/api/export/reveal") {
    state.reveal = reveal;
    $id("savedTitle").textContent = title;
    $id("savedText").textContent = text;
    $id("savedOpenBtn").hidden = !canOpen;
    if (!$id("savedDialog").open) $id("savedDialog").showModal();
  }

  async function exportFile(ev, what) {
    const link = ev.currentTarget;
    if (!IN_APP_WINDOW) {
      if (what === "places") showToast("正在生成 Excel，照片很多时需要稍等。");
      return;
    }
    ev.preventDefault();
    if (link.dataset.busy) return;
    const label = link.textContent;
    link.dataset.busy = "1";
    link.setAttribute("aria-disabled", "true");
    link.textContent = "正在导出…";
    try {
      const result = await postJson("/api/export/save", { what, located: $id("placesLocated").checked });
      if (result.saved) showSaved("已导出", `已保存到：${result.path}`, true);
    } catch (err) {
      showSaved("没有导出", err.message, false);
    } finally {
      delete link.dataset.busy;
      link.removeAttribute("aria-disabled");
      link.textContent = label;
    }
  }

  // ---------------------------------------------------------------- hidden screenshots / documents
  function updateExcluded(status = null) {
    const ex = state.excluded;
    const hidden = ex.view === "hidden";
    document.querySelectorAll("[data-excluded-view]").forEach((b) => {
      b.classList.toggle("active", b.dataset.excludedView === ex.view);
      b.setAttribute("aria-pressed", String(b.dataset.excludedView === ex.view));
      b.disabled = ex.busy;
    });
    const apply = $id("excludedApplyBtn");
    apply.disabled = ex.busy || !ex.picked.size;
    apply.textContent = (hidden ? "放回普通搜索" : "重新隔离") + (ex.picked.size ? `（${ex.picked.size}）` : "");
    $id("excludedAllBtn").disabled = ex.busy || !ex.hits.length;
    $id("moreExcludedBtn").hidden = ex.hits.length >= ex.total;
    $id("moreExcludedBtn").disabled = ex.busy;
    $id("excludedStatus").textContent = status !== null ? status
      : (ex.total ? `共 ${ex.total.toLocaleString()} 张，已显示 ${ex.hits.length}` : (hidden ? "没有被隔离的图片" : "还没有放回过图片"));
  }

  function excludedTile(hit) {
    const ex = state.excluded;
    const tile = document.createElement("div");
    tile.className = "person-tile";
    tile.dataset.id = hit.id;
    const open = document.createElement("button");
    open.type = "button";
    open.className = "person-open";
    open.title = `${hit.name} · ${fmtDateTime(hit.taken_at)}`;
    open.setAttribute("aria-label", `查看 ${hit.name}`);
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = "";
    img.src = `/api/thumb/${hit.id}?size=320`;
    open.appendChild(img);
    open.addEventListener("click", () => openGallery("excluded", ex.hits.indexOf(hit)));
    const pick = document.createElement("input");
    pick.type = "checkbox";
    pick.checked = ex.picked.has(hit.id);
    pick.setAttribute("aria-label", `选择 ${hit.name}`);
    pick.addEventListener("change", () => {
      if (pick.checked) ex.picked.add(hit.id);
      else ex.picked.delete(hit.id);
      updateExcluded();
    });
    const text = document.createElement("p");
    text.className = "excluded-text";
    text.textContent = hit.text ? `文字：${hit.text}` : hit.name;
    text.title = hit.text || hit.name;
    tile.append(open, pick, text);
    return tile;
  }

  async function loadExcluded(view, reset) {
    const ex = state.excluded;
    if (ex.busy) return;
    if (reset) {
      Object.assign(ex, { view, total: 0, hits: [] });
      ex.picked.clear();
      $id("excludedGrid").replaceChildren();
    }
    ex.busy = true;
    updateExcluded("正在读取…");
    let status = null;
    try {
      const data = await requestJson(`/api/excluded?view=${ex.view}&offset=${ex.hits.length}`);
      ex.total = data.total;
      ex.hits.push(...data.items);
      $id("excludedGrid").append(...data.items.map(excludedTile));
    } catch (err) {
      status = err.message;
    }
    ex.busy = false;
    updateExcluded(status);
  }

  async function applyExcluded() {
    const ex = state.excluded;
    const ids = [...ex.picked];
    if (ex.busy || !ids.length) return;
    ex.busy = true;
    const hide = ex.view === "restored";
    let done = 0;
    let failed = 0;
    let error = "";
    try {
      // Small steps: each photo is read again, and the user can see it moving.
      for (let i = 0; i < ids.length; i += 4) {
        updateExcluded(`正在处理 ${i} / ${ids.length}…`);
        const result = await postJson("/api/excluded", { ids: ids.slice(i, i + 4), hidden: hide });
        const gone = new Set(result.done);
        ex.hits = ex.hits.filter((h) => !gone.has(h.id));
        ex.total -= gone.size;
        done += gone.size;
        failed += result.failed.length;
        gone.forEach((id) => {
          ex.picked.delete(id);
          $id("excludedGrid").querySelector(`[data-id="${id}"]`)?.remove();
        });
      }
    } catch (err) {
      error = err.message;
    }
    ex.busy = false;
    let status = `已${hide ? "重新隔离" : "放回普通搜索"} ${done} 张。`;
    if (failed) status += ` ${failed} 张读不到原文件（可能已移走，或移动硬盘没有连接）。`;
    if (error) status += ` ${error}`;
    if (!ex.hits.length && ex.total > 0) await loadExcluded(ex.view, true);
    updateExcluded(status);
    refreshStats().catch(() => {});
  }

  function bindExcludedEvents() {
    const dialog = $id("excludedDialog");
    $id("openExcludedBtn").addEventListener("click", () => {
      if (!dialog.open) dialog.showModal();
      loadExcluded("hidden", true);
    });
    $id("closeExcludedBtn").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (ev) => { if (ev.target === dialog) dialog.close(); });
    document.querySelectorAll("[data-excluded-view]").forEach((b) => {
      b.addEventListener("click", () => loadExcluded(b.dataset.excludedView, true));
    });
    $id("moreExcludedBtn").addEventListener("click", () => loadExcluded(state.excluded.view, false));
    $id("excludedApplyBtn").addEventListener("click", applyExcluded);
    $id("excludedAllBtn").addEventListener("click", () => {
      const ex = state.excluded;
      ex.hits.forEach((h) => ex.picked.add(h.id));
      $id("excludedGrid").querySelectorAll("input").forEach((box) => { box.checked = true; });
      updateExcluded();
    });
  }

  // ---------------------------------------------------------------- events / startup
  function bindEvents() {
    $id("searchForm").addEventListener("submit", (ev) => {
      ev.preventDefault();
      runSearch($id("query").value);
    });

    document.querySelectorAll("[data-query]").forEach((button) => {
      button.addEventListener("click", () => {
        const q = button.getAttribute("data-query") || "";
        $id("query").value = q;
        runSearch(q);
      });
    });

    $id("topK").addEventListener("change", () => {
      if (state.searched && $id("query").value.trim() && !state.busy) {
        runSearch($id("query").value);
      }
    });

    $id("namedOnly").addEventListener("change", (ev) => {
      try { localStorage.setItem("mediaking.namedOnly", ev.target.checked ? "1" : "0"); } catch (_err) { /* ignore */ }
      renderPeople();
    });
    $id("collapseBursts").addEventListener("change", () => {
      const checked = Boolean($id("collapseBursts").checked);
      state.collapseBursts = checked;
      try { localStorage.setItem("mediaking.collapseBursts", checked ? "1" : "0"); } catch (_err) { /* ignore */ }
      if (state.searched && $id("query").value.trim() && !state.busy) {
        runSearch($id("query").value);
      }
    });

    $id("includeText").addEventListener("change", () => {
      if (state.searched && $id("query").value.trim() && !state.busy) {
        runSearch($id("query").value);
      }
    });

    $id("loadMoreBtn").addEventListener("click", loadMoreResults);

    $id("uploadBtn").addEventListener("click", () => {
      if (!state.stats || !Array.isArray(state.stats.folders) || !state.stats.folders.length) {
        openIndexDialog();
        showToast("请先添加并索引一个相册文件夹，导入的文件会保存在里面。");
        return;
      }
      if (state.remote) {                    // on the phone: straight to its photos
        $id("uploadInput").click();
        return;
      }
      const root = String(state.stats.folders[0]).replace(/[\\/]+$/, "");
      $id("importFolder").textContent = root + (root.includes("\\") ? "\\" : "/") + "手机上传";
      $id("importDialog").showModal();
    });
    $id("closeImportBtn").addEventListener("click", () => $id("importDialog").close());
    $id("importDialog").addEventListener("click", (ev) => { if (ev.target === ev.currentTarget) ev.currentTarget.close(); });
    $id("importOpenIndexBtn").addEventListener("click", () => { $id("importDialog").close(); openIndexDialog(); });
    $id("importPickBtn").addEventListener("click", () => { $id("importDialog").close(); $id("uploadInput").click(); });
    $id("uploadInput").addEventListener("change", (ev) => {
      uploadFiles(ev.target.files);
    });
    $id("indexGpu").addEventListener("change", saveGpu);
    $id("autoIndexSelect").addEventListener("change", saveAutoIndex);
    $id("saveRemoteBtn").addEventListener("click", saveRemoteSettings);
    $id("loginForm").addEventListener("submit", handleLogin);
    $id("logoutBtn").addEventListener("click", handleLogout);

    $id("openIndexBtn").addEventListener("click", openIndexDialog);
    $id("emptyIndexBtn").addEventListener("click", () => {
      openIndexDialog();
      openFolderPicker();
    });
    $id("openFolderPickerBtn").addEventListener("click", openFolderPicker);
    $id("closePickerBtn").addEventListener("click", () => $id("folderPickerDialog").close());
    $id("pickerCancelBtn").addEventListener("click", () => $id("folderPickerDialog").close());
    $id("pickerUpBtn").addEventListener("click", () => {
      if (state.pickerParent) browsePickerDir(state.pickerParent);
    });
    $id("pickerGoBtn").addEventListener("click", () => browsePickerDir($id("pickerPathInput").value));
    $id("pickerPathInput").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        browsePickerDir($id("pickerPathInput").value);
      }
    });
    $id("pickerNativeBtn").addEventListener("click", pickNativeFolder);
    $id("pickerAddBtn").addEventListener("click", () => commitPickedFolder(false));
    $id("pickerAddAndStartBtn").addEventListener("click", () => commitPickedFolder(true));
    $id("folderPickerDialog").addEventListener("click", (ev) => {
      if (ev.target === $id("folderPickerDialog")) $id("folderPickerDialog").close();
    });
    $id("closeIndexBtn").addEventListener("click", () => $id("indexDialog").close());
    $id("startIndexBtn").addEventListener("click", startIndex);
    $id("startOcrBtn").addEventListener("click", async () => {
      try {
        state.job = (await postJson("/api/ocr", {})).job;
        schedulePoll(0);
      } catch (err) { showToast(err.message, true); }
    });
    $id("quitBtn").addEventListener("click", quitApp);
    bindPeopleEvents();
    bindPlacesEvents();
    bindExcludedEvents();
    bindAutoLoading();
    bindBackupEvents();

    const dialog = $id("indexDialog");
    dialog.addEventListener("click", (ev) => {
      if (ev.target === dialog) dialog.close();
    });

    const gallery = $id("galleryDialog");
    $id("galleryOpen").addEventListener("click", async (ev) => {
      try {
        await postJson("/api/original/open", { id: Number(ev.currentTarget.dataset.media) });
        showToast("已用默认程序打开");
      } catch (err) { showToast(err.message, true); }
    });
    $id("galleryFolderOpen").addEventListener("click", openGalleryFolder);
    $id("galleryClose").addEventListener("click", closeGallery);
    $id("galleryPrev").addEventListener("click", () => stepGallery(-1));
    $id("galleryNext").addEventListener("click", () => stepGallery(1));
    gallery.addEventListener("click", (ev) => {
      if (ev.target === gallery) closeGallery();
    });
    gallery.addEventListener("close", () => {
      state.gallery = null;
      $id("galleryMedia").replaceChildren();
      $id("galleryFaces").hidden = true;
      $id("galleryBurstBar").hidden = true;
      $id("galleryBurstStrip").replaceChildren();
    });
    document.addEventListener("keydown", (ev) => {
      if (!gallery.open || !state.gallery) return;
      if (ev.target instanceof HTMLInputElement) return; // typing a name
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stepGallery(-1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stepGallery(1);
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        closeGallery();
      }
    }, true);
  }

  async function init() {
    try {
      $id("namedOnly").checked = localStorage.getItem("mediaking.namedOnly") === "1";
      const savedCollapse = localStorage.getItem("mediaking.collapseBursts") === "1";
      state.collapseBursts = savedCollapse;
      $id("collapseBursts").checked = savedCollapse;
    } catch (_err) { /* ignore */ }
    bindEvents();
    let health = null;
    try {
      health = await requestJson("/api/health");
      if (health && health.version) $id("versionInfo").textContent = `MediaKing v${health.version}`;
      if (health && health.remote) {
        state.remote = true;
        $id("backupBox").hidden = true;     // files are chosen on the computer itself
        document.querySelectorAll("[data-restore]").forEach((b) => { b.hidden = true; });
        $id("quitBtn").hidden = true;
        $id("localBadgeText").textContent = "私有直连 · 本机存储";
      }
      if (health && health.resident) {
        state.resident = true;
        $id("quitBtn").textContent = "退出后台";
        $id("quitBtn").title = "彻底停止后台驻留服务（平时直接关闭窗口即可在后台继续索引）";
      }
      if (health && health.auth_required) {
        $id("logoutBtn").hidden = false;
      }
    } catch (_err) { /* proceed to load */ }

    if (health && health.auth_required && !health.authenticated) {
      showLoginScreen();
      return;
    }
    await loadAppData();
  }

  init();
})();
