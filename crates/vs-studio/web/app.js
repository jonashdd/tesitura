// ============================================================================
// VoiceStudio Minimal Studio UI — Local Workstation (Qwen3-TTS 1.7B)
// ============================================================================

const LEGACY_SANTA_ELENA_PREFIX = "[thoughtful] Hacer un pacto con el diablo";

const SAMPLE_PRO_SHOWCASE = `[thoughtful] A las tres de la mañana nadie llama a una puerta con buenas noticias. [sighs] O al menos eso repetía Elena cada vez que cerraba el estudio de sonido.

[tense] Aquella madrugada, el medidor de audio se encendió solo con una señal totalmente imposible: alguien estaba respirando al otro lado de la cabina completamente vacía.

[whisper] «No apagues la grabación todavía. Escucha bien lo que dejaste abierto.»

[chuckles] [sarcastic] «Qué brillante idea quedarme sola hasta tarde», dijo ella, forzando una risa seca mientras el pulso le subía al cuello.

[dramatic] Pero al revisar la onda en pantalla, el miedo se volvió puro asombro. [pause 400ms] [awed] La grabación no estaba repitiendo su voz: estaba narrando, palabra por palabra, la historia que ella todavía no se atrevía a escribir.`;

const MAX_UPLOAD_BYTES = 1500 * 1024 * 1024;
const DRAFT_STORAGE_KEY = "vs_studio_draft_v1";

function formatRecClock(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function pickSupportedAudioMime() {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  for (const mime of candidates) {
    if (typeof MediaRecorder.isTypeSupported === "function" && MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return "";
}

function extFromAudioMime(mime) {
  const m = String(mime || "").toLowerCase();
  if (m.includes("ogg")) return "ogg";
  if (m.includes("mp4") || m.includes("m4a")) return "m4a";
  if (m.includes("wav")) return "wav";
  return "webm";
}

function extractPlainProse(raw) {
  return String(raw || "")
    .replace(/\[[^\[\]]{1,64}\]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function countSpokenWords(raw) {
  const plain = extractPlainProse(raw);
  if (!plain) return 0;
  const matches = plain.match(/[\p{L}\p{N}]+/gu);
  return matches ? matches.length : 0;
}

// Exact 1:1 parity with `resolve_tag()` pause patterns in `crates/vs-domain/src/tags.rs`
const PAUSE_TAG_RE = /^(?:pause|pausa|silencio|beat)(?:[\s:=]+\d+(?:\.\d+)?\s*(?:ms|s)?)?$/;
const PAUSE_SHORTHAND_KEYS = new Set([
  "pauseshort",
  "pausacorta",
  "beatcorto",
  "shortpause",
  "pauselong",
  "pausalarga",
  "silenciodramatico",
  "longpause",
]);

const TAG_CATEGORY_SECTIONS = [
  {
    key: "reaction",
    title: "Reacciones reales",
    hint: "Punto verde = clip real de la voz activa",
  },
  {
    key: "intimacy",
    title: "Susurro e intimidad",
    hint: "Estilo whisper real o EQ cercano",
  },
  {
    key: "acting",
    title: "Actuación y emoción",
    hint: "Actuación + dinámica por frase",
  },
  {
    key: "pacing",
    title: "Ritmo y pausas",
    hint: "atempo limpio + silencios exactos",
  },
];

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function stripAccentsLower(str) {
  return String(str || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

function slugifyFilename(title, fallback = "discurso") {
  const clean = stripAccentsLower(title)
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 60);
  return clean || fallback;
}

function formatClock(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

function formatRelTime(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    return d.toLocaleString("es-AR", {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch (_) {
    return iso;
  }
}

function avatarToneClass(voiceId) {
  const id = String(voiceId || "").toLowerCase();
  if (id.includes("terror")) return "tone-terror";
  if (id.includes("animado")) return "tone-animado";
  if (id.includes("curiosidad")) return "tone-curiosidad";
  return "";
}

function formatLanguageBadge(lang) {
  const map = {
    "es-MX": "MX",
    "es-419": "LATAM",
    "es-CO": "CO",
    "es-AR": "AR",
    "es-ES": "ES",
    es: "ES",
    en: "EN",
  };
  return map[lang] || String(lang || "ES").toUpperCase();
}

function formatSourceLabel(source) {
  switch (source) {
    case "voice_pack":
      return "Multi-Estilo";
    case "starter_latam":
      return "Voz LatAm";
    case "ai_designed":
      return "IA Offline";
    case "uploaded":
      return "Subida";
    case "director_refs":
      return "Referencia ES";
    case "omnivoice_db":
      return "Vault";
    default:
      return source || "Local";
  }
}

const VOICE_STYLE_DEFS = [
  { key: "default", label: "Base / Narrador", hint: "Texto normal y [thoughtful]" },
  { key: "whisper", label: "Susurro real", hint: "[whisper], [softly], [awed]" },
  { key: "dramatic", label: "Dramático / Tenso", hint: "[dramatic], [tense], [menacing], [urgent]" },
  { key: "amused", label: "Burlón / Alegre", hint: "[chuckles], [sarcastic], [excited], [warm]" },
];

const VOICE_REACTION_DEFS = [
  { key: "sigh", label: "Suspiro ([sighs])", hint: "Exhalación natural antes de la frase" },
  { key: "chuckle", label: "Risa ([chuckles])", hint: "Risita seca / sonrisa vocal real" },
  { key: "breath", label: "Respiración ([breath])", hint: "Inhalación tensa antes del giro" },
];

function formatVoicePackCounts(voice) {
  const styles = Object.keys(voice?.styles || {}).length;
  const reactions = Object.keys(voice?.reactions || {}).length;
  return { styles, reactions, isMultiStyle: styles > 0 || reactions > 0 };
}

function formatEngineBadge(engine) {
  return engine === "voxcpm2" ? "VoxCPM2 48kHz" : "Qwen3-TTS";
}

function showToast(msg, kind = "info") {
  const wrap = document.getElementById("toast-container");
  if (!wrap) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 4400);
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

async function apiStreamFile(url, file) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": file.type || "application/octet-stream" },
    body: file,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

async function fileToBase64(file) {
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

// ── INLINE TAG HIGHLIGHTER ──────────────────────────────────────────────────

function renderHighlightedText(raw, tagCategoryByKey) {
  const safe = raw.endsWith("\n") ? `${raw} ` : raw;
  const re = /\[([^\[\]]{1,64})\]/g;
  let html = "";
  let last = 0;
  let m;
  while ((m = re.exec(safe)) !== null) {
    html += escapeHtml(safe.slice(last, m.index));
    const normInner = stripAccentsLower(m[1].trim());
    const compact = normInner.replace(/[^a-z0-9]/g, "");
    let cls = "inline-tag-pill unknown";
    if (PAUSE_TAG_RE.test(normInner) || PAUSE_SHORTHAND_KEYS.has(compact)) {
      cls = "inline-tag-pill cat-pacing";
    } else if (tagCategoryByKey.has(compact)) {
      cls = `inline-tag-pill cat-${tagCategoryByKey.get(compact)}`;
    }
    html += `<span class="${cls}">${escapeHtml(m[0])}</span>`;
    last = re.lastIndex;
  }
  html += escapeHtml(safe.slice(last));
  return html;
}

// ── STUDIO CONTROLLER ───────────────────────────────────────────────────────

class VoiceStudioApp {
  constructor() {
    this.state = {
      activeView: "tts",
      inspectorTab: "settings",
      doctor: null,
      playbooks: [],
      tags: [],
      tagCategoryByKey: new Map(),
      voices: [],
      speeches: [],
      selectedVoiceId: "narrador_david_mx",
      engine: "qwen3_tts",
      voxcpmMode: "controllable",
      voxcpmCfg: 2.0,
      voxcpmQuality: "studio",
      voxcpmDenoise: false,
      continuousTake: true,
      reactionSfx: false,
      temperature: 0.62,
      batchSize: 3,
      autoTagNiche: "auto",
      polishOnAutoTag: true,
      autoTagPassIndex: 0,
      lastAutoTagBaseProse: null,
      tagSearchQuery: "",
      detectedNicheId: "terror",
      parsedWordCount: null,
      parsedEstSeconds: 0,
      parsedBlockCount: 0,
      speed: 1.00,
      keepWarm: true,
      forceRegenerate: false,
      masterEnabled: true,
      seed: "",
      activeJobId: null,
      activeJob: null,
      lastCacheStats: null,
      activeSpeech: null,
      activePhrases: [],
      activeCaptions: [],
      rerollingPhraseIndex: null,
      historySearchQuery: "",
      playingPreviewUrl: null,
      packModalVoiceId: null,
      packUploadTarget: null,
      packBusySlot: null,
      activeLoraJob: null,
      loraPollTimer: null,
      micRecordingTarget: null,
      micElapsedSec: 0,
      uploadMicPreviewUrl: null,
      busyEvicting: false,
      confirmDeleteSpeechId: null,
      confirmDeleteVoiceId: null,
      pendingUploadFile: null,
      lastCaretStart: SAMPLE_PRO_SHOWCASE.length,
      lastCaretEnd: SAMPLE_PRO_SHOWCASE.length,
      acOpen: false,
      acItems: [],
      acIndex: 0,
      acStartPos: 0,
    };

    this.mainAudio = document.getElementById("main-audio-player");
    this.previewAudio = document.getElementById("preview-audio-player");
    this.progressAudio = new Audio();
    const rawVol = localStorage.getItem("vs_volume_v2");
    const savedVol = rawVol === null || rawVol === "" ? NaN : Number(rawVol);
    this.volumeLevel = Number.isFinite(savedVol) ? Math.max(0, Math.min(1, savedVol)) : 0.6;
    this.lastNonZeroVolume = this.volumeLevel > 0 ? this.volumeLevel : 0.6;
    this.applyVolume(this.volumeLevel);
    this.progressPreview = {
      active: false,
      started: false,
      nextIndex: 1,
      waiting: false,
      jobStartMs: 0,
      synthStartMs: 0,
      lastDoneNew: 0,
      lastSampleMs: 0,
      emaSecPerNew: null,
      estimatedEndMs: null,
      lastDisplayedSec: null,
      readySegs: [],
      totalPhrases: 0,
      playedDurBefore: 0,
      estTotalDur: 0,
      pendingCompletion: null,
    };
    this.progressAudio.addEventListener("ended", () => this.advanceProgressPreview());
    this.progressAudio.addEventListener("timeupdate", () => this.updateLiveScrubBar());
    this.progressAudio.addEventListener("error", () => {
      if (this.progressPreview.active) {
        this.stopProgressPreview(true);
      }
    });
    this.mainAudio.addEventListener("play", () => this.stopProgressPreview(true));
    this.parseDebounce = null;
    this.draftSaveTimer = null;
    this.pollTimer = null;
    this.pollInFlight = false;
    this.isScrubbing = false;
    this.vramTimer = null;
    this.mediaRecorder = null;
    this.micStream = null;
    this.micChunks = [];
    this.micTimerInterval = null;
    this.micCancelOnStop = false;
  }

  loadDraftFromStorage() {
    try {
      const raw = window.localStorage?.getItem(DRAFT_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch (_) {
      return null;
    }
  }

  saveDraftNow() {
    try {
      const editor = document.getElementById("tts-editor");
      const payload = {
        text: editor ? editor.value : "",
        voiceId: this.state.selectedVoiceId,
        engine: this.state.engine === "voxcpm2" ? "voxcpm2" : "qwen3_tts",
        voxcpmMode: this.state.voxcpmMode,
        voxcpmCfg: this.state.voxcpmCfg,
        voxcpmQuality: this.state.voxcpmQuality,
        voxcpmDenoise: this.state.voxcpmDenoise,
        continuousTake: this.state.continuousTake,
        reactionSfx: this.state.reactionSfx,
        niche: this.state.autoTagNiche,
        temperature: this.state.temperature,
        batchSize: this.state.batchSize,
        batchDefaultVersion: 2,
        speed: this.state.speed,
        masterEnabled: this.state.masterEnabled,
        keepWarm: this.state.keepWarm,
        seed: this.state.seed,
      };
      window.localStorage?.setItem(DRAFT_STORAGE_KEY, JSON.stringify(payload));
    } catch (_) {}
  }

  scheduleSaveDraft() {
    clearTimeout(this.draftSaveTimer);
    this.draftSaveTimer = setTimeout(() => this.saveDraftNow(), 300);
  }

  async init() {
    this.bindEvents();

    const editor = document.getElementById("tts-editor");
    const saved = this.loadDraftFromStorage();
    if (saved) {
      const rawSaved = typeof saved.text === "string" ? saved.text : SAMPLE_PRO_SHOWCASE;
      const trimmedSaved = rawSaved.trim();
      const isLegacyDefault =
        trimmedSaved.startsWith(LEGACY_SANTA_ELENA_PREFIX) &&
        trimmedSaved.endsWith("salió hacia el lindero.");
      editor.value = isLegacyDefault ? SAMPLE_PRO_SHOWCASE : rawSaved;
      if (typeof saved.voiceId === "string" && saved.voiceId.trim()) {
        this.state.selectedVoiceId = saved.voiceId.trim();
      }
      this.state.engine = saved.engine === "voxcpm2" ? "voxcpm2" : "qwen3_tts";
      if (saved.voxcpmMode === "ultimate" || saved.voxcpmMode === "controllable") {
        this.state.voxcpmMode = saved.voxcpmMode;
      }
      if (Number.isFinite(Number(saved.voxcpmCfg))) {
        this.state.voxcpmCfg = Math.min(3.0, Math.max(1.3, Number(saved.voxcpmCfg)));
      }
      if (["fast", "studio", "ultra"].includes(saved.voxcpmQuality)) {
        this.state.voxcpmQuality = saved.voxcpmQuality;
      }
      if (typeof saved.voxcpmDenoise === "boolean") {
        this.state.voxcpmDenoise = saved.voxcpmDenoise;
      }
      if (typeof saved.continuousTake === "boolean") {
        this.state.continuousTake = saved.continuousTake;
      }
      if (typeof saved.reactionSfx === "boolean") {
        this.state.reactionSfx = saved.reactionSfx;
      }
      if (typeof saved.niche === "string" && saved.niche.trim()) {
        this.state.autoTagNiche = saved.niche;
      }
      if (Number.isFinite(Number(saved.temperature))) {
        this.state.temperature = Math.min(1.1, Math.max(0.4, Number(saved.temperature)));
      }
      if (Number.isFinite(Number(saved.batchSize))) {
        const loadedBatch = Math.min(4, Math.max(1, Math.round(Number(saved.batchSize))));
        const isLegacyDefault = !saved.batchDefaultVersion && loadedBatch === 2;
        this.state.batchSize = isLegacyDefault ? 3 : loadedBatch;
      }
      if (Number.isFinite(Number(saved.speed))) {
        this.state.speed = Math.min(1.25, Math.max(0.75, Number(saved.speed)));
      }
      if (typeof saved.masterEnabled === "boolean") {
        this.state.masterEnabled = saved.masterEnabled;
      }
      if (typeof saved.keepWarm === "boolean") {
        this.state.keepWarm = saved.keepWarm;
      }
      if (typeof saved.seed === "string") {
        this.state.seed = saved.seed;
      }
      document.querySelectorAll("[data-autotag-niche]").forEach((el) => {
        el.classList.toggle("active", el.dataset.autotagNiche === this.state.autoTagNiche);
      });
    } else {
      editor.value = SAMPLE_PRO_SHOWCASE;
    }

    this.state.lastCaretStart = editor.value.length;
    this.state.lastCaretEnd = editor.value.length;
    this.updateControlVisuals();

    await this.refreshAll();
    this.syncEditorVisuals();
    this.schedulePreviewParse();
    await this.reattachActiveJobIfAny();

    // Pause nvidia-smi polling when tab is hidden
    this.startVramPolling();
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        this.pollVramOnly();
      }
    });

    // Keep textarea & backdrop synced across viewport resizes
    const shell = document.getElementById("tag-editor-shell");
    if (shell && typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => this.syncEditorVisuals());
      ro.observe(shell);
    }
  }

  startVramPolling() {
    clearInterval(this.vramTimer);
    this.vramTimer = setInterval(() => {
      if (document.hidden) return;
      this.pollVramOnly();
    }, 9000);
  }

  async refreshAll() {
    try {
      const [doctor, playbooks, tags, voices, speeches] = await Promise.all([
        apiJson("/api/doctor"),
        apiJson("/api/playbooks"),
        apiJson("/api/tags"),
        apiJson("/api/voices"),
        apiJson("/api/speeches"),
      ]);
      this.state.doctor = doctor;
      this.state.playbooks = playbooks;
      this.state.tags = tags;
      this.buildTagCategoryMap(tags);
      this.state.voices = voices;
      this.state.speeches = speeches;

      if (!voices.some((v) => v.id === this.state.selectedVoiceId) && voices.length > 0) {
        this.state.selectedVoiceId = voices[0].id;
      }

      this.renderVramRail();
      this.renderModelStatus();
      this.renderSelectedVoice();
      this.renderTagPalettePopover();
      this.updateMasterLufsLabel();
      this.renderHistoryTab();
      this.renderVoicesView();
      this.renderDoctorView();
      this.syncEditorVisuals();
    } catch (err) {
      showToast(`Error inicializando estudio: ${err.message}`, "error");
    }
  }

  async reattachActiveJobIfAny() {
    try {
      const jobs = await apiJson("/api/tts/jobs");
      const active = (jobs || []).find(
        (j) => j.status === "queued" || j.status === "running"
      );
      if (active) {
        this.state.activeJobId = active.job_id;
        this.state.activeJob = active;
        document.getElementById("btn-generate-speech").disabled = true;
        document.getElementById("gen-btn-label").textContent = "Generando...";
        this.renderDock();
        this.startJobPolling(active.job_id);
      }
    } catch (_) {}
  }

  buildTagCategoryMap(tags) {
    const map = new Map();
    const norm = (s) => stripAccentsLower(s).replace(/[^a-z0-9]/g, "");
    for (const t of tags) {
      const cat = t.category || "acting";
      map.set(norm(t.canonical), cat);
      for (const a of t.aliases || []) {
        map.set(norm(a), cat);
      }
    }
    this.state.tagCategoryByKey = map;
  }

  positionAutotagPopover() {
    const pop = document.getElementById("autotag-popover");
    const chev = document.getElementById("btn-autotag-chevron");
    if (!pop || !chev || pop.hidden) return;
    const rect = chev.getBoundingClientRect();
    const bottom = Math.max(16, window.innerHeight - rect.top + 10);
    const right = Math.max(16, window.innerWidth - rect.right);
    const maxHeight = Math.min(460, Math.max(220, rect.top - 24));
    pop.style.top = "auto";
    pop.style.left = "auto";
    pop.style.bottom = `${Math.round(bottom)}px`;
    pop.style.right = `${Math.round(right)}px`;
    pop.style.maxHeight = `${Math.round(maxHeight)}px`;
  }

  setAutotagPopoverOpen(open) {
    const pop = document.getElementById("autotag-popover");
    const chev = document.getElementById("btn-autotag-chevron");
    if (!pop || !chev) return;
    pop.hidden = !open;
    chev.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      this.renderTagPalettePopover();
      this.positionAutotagPopover();
    }
  }

  renderTagPalettePopover() {
    const slot = document.getElementById("autotag-palette-slot");
    const countPill = document.getElementById("autotag-count-pill");
    if (!slot) return;

    const voice = this.getSelectedVoice();
    const voiceReactions = voice?.reactions || {};
    const hasRealWhisper = Boolean(voice?.styles?.whisper?.wav_path);
    const q = stripAccentsLower(this.state.tagSearchQuery || "").trim();

    const filtered = this.state.tags.filter((t) => {
      if (!q) return true;
      return (
        stripAccentsLower(t.canonical).includes(q) ||
        stripAccentsLower(t.example_token || "").includes(q) ||
        stripAccentsLower(t.label_es).includes(q) ||
        stripAccentsLower(t.description_es).includes(q) ||
        (t.aliases || []).some((a) => stripAccentsLower(a).includes(q))
      );
    });

    if (countPill) {
      countPill.textContent = q
        ? `${filtered.length} / ${this.state.tags.length} etiquetas`
        : `${this.state.tags.length} etiquetas`;
    }

    if (!filtered.length) {
      slot.innerHTML = `<div class="palette-empty">No hay etiquetas que coincidan con «${escapeHtml(this.state.tagSearchQuery)}».</div>`;
      return;
    }

    slot.innerHTML = TAG_CATEGORY_SECTIONS.map((sec) => {
      const items = filtered.filter((t) => t.category === sec.key);
      if (!items.length) return "";
      const chipsHtml = items
        .map((t) => {
          const token = t.example_token || `[${t.canonical}]`;
          const hasRealReaction =
            Boolean(t.reaction_sound && voiceReactions[t.reaction_sound]);
          const hasRealIntimacy = sec.key === "intimacy" && hasRealWhisper;
          const hasLiveVoiceMatch = hasRealReaction || hasRealIntimacy;
          const bucketLabels = {
            default: { short: "base", full: "base (default)" },
            dramatic: { short: "dram.", full: "dramático" },
            amused: { short: "anim.", full: "animado / burlón (amused)" },
            whisper: { short: "sus.", full: "susurro (whisper)" },
          };
          const bucketInfo = bucketLabels[t.style_bucket] || bucketLabels.default;
          const liveTitle = hasRealReaction
            ? ` · Clip real de ${voice?.name || "voz"} (${t.reaction_sound})`
            : hasRealIntimacy
              ? ` · Estilo susurro real de ${voice?.name || "voz"}`
              : "";
          const aliasNote = (t.aliases || []).length
            ? ` (alias: ${t.aliases.slice(0, 3).join(", ")})`
            : "";
          const fullTitle = `${t.description_es}${aliasNote} · Clip de estilo: ${bucketInfo.full}${liveTitle}`;
          return `
            <button type="button" class="palette-chip cat-${escapeHtml(sec.key)}" data-insert-tag="${escapeHtml(token)}" title="${escapeHtml(fullTitle)}">
              ${hasLiveVoiceMatch ? `<span class="voice-ready-dot" aria-hidden="true"></span>` : ""}
              <span class="palette-chip-tok">${escapeHtml(token)}</span>
              <span class="palette-chip-lbl">${escapeHtml(t.label_es)}</span>
              <span class="palette-chip-bucket" aria-hidden="true">${escapeHtml(bucketInfo.short)}</span>
            </button>
          `;
        })
        .join("");

      return `
        <section class="tag-cat-section" data-cat="${escapeHtml(sec.key)}">
          <div class="tag-cat-head">
            <span class="tag-cat-title">${escapeHtml(sec.title)}</span>
            <span class="tag-cat-hint">${escapeHtml(sec.hint)}</span>
          </div>
          <div class="tag-chip-grid">${chipsHtml}</div>
        </section>
      `;
    }).join("");
  }

  async pollVramOnly() {
    try {
      this.state.doctor = await apiJson("/api/doctor");
      this.renderVramRail();
      this.renderModelStatus();
      if (this.state.activeView === "doctor") {
        this.renderDoctorView();
      }
    } catch (_) {}
  }

  // ── RENDERERS ─────────────────────────────────────────────────────────────

  renderModelStatus() {
    const dot = document.getElementById("model-ready-dot");
    const doc = this.state.doctor;
    if (!dot || !doc) return;

    const vram = doc.vram || {};
    const isVox = this.state.engine === "voxcpm2";
    const info = isVox ? doc.voxcpm2 || {} : doc.qwen3_tts || {};

    let label = "Sin motor";
    let cls = "danger";
    if (vram.total_mb === 0) {
      label = "Sin GPU";
      cls = "danger";
    } else if (!info.available) {
      label = "Sin motor";
      cls = "danger";
    } else if (!info.offline_ready) {
      label = "Descarga 1.ª vez";
      cls = "warn";
    } else if (isVox) {
      label = info.sdpa_kv_slice_patched ? "SDPA 48 kHz" : "Listo 48 kHz";
      cls = "ok";
    } else {
      label = "CUDA Graph";
      cls = "ok";
    }

    dot.textContent = label;
    dot.className = `status-pill ${cls}`;
  }

  updateMasterLufsLabel() {
    const el = document.getElementById("master-lufs-desc");
    if (!el) return;
    const activeNiche =
      this.state.autoTagNiche !== "auto"
        ? this.state.autoTagNiche
        : this.state.detectedNicheId;
    const pb = this.state.playbooks.find((p) => p.id === activeNiche);
    if (pb) {
      el.textContent = `High-pass 65 Hz + EBU R128 (${Number(pb.loudness_lufs).toFixed(1)} LUFS · ${pb.name})`;
    } else {
      el.textContent = "High-pass 65 Hz + EBU R128 (objetivo según nicho)";
    }
  }

  renderVramRail() {
    const slot = document.getElementById("vram-rail-slot");
    const vram = this.state.doctor?.vram;
    if (!vram) return;
    const totalGb = (vram.total_mb / 1024).toFixed(1);
    const freeGb = (vram.free_mb / 1024).toFixed(1);
    const usedPct =
      vram.total_mb > 0
        ? Math.min(100, Math.round((vram.used_mb / vram.total_mb) * 100))
        : 0;
    const noGpu = vram.total_mb === 0;
    const competing = Array.isArray(vram.competing_apps) ? vram.competing_apps : [];
    const severeLow = !noGpu && vram.free_mb < 3500 && !vram.active_owner;
    const warn = !vram.safe_for_voxcpm2 || competing.length > 0 || severeLow;
    const dotCls = noGpu || severeLow ? "danger" : warn ? "warn" : "";
    const barCls = severeLow ? "danger" : warn ? "warn" : "";

    let competingHtml = "";
    if (competing.length > 0 && !vram.active_owner) {
      competingHtml = `<div class="vram-competing-warn" title="${escapeHtml(vram.warning || "")}">⚠ GPU ocupada: <strong>${escapeHtml(competing.join(", "))}</strong></div>`;
    } else if (severeLow && vram.warning) {
      competingHtml = `<div class="vram-competing-warn" title="${escapeHtml(vram.warning)}">⚠ VRAM baja (${freeGb} GB libres) — cerrá apps GPU</div>`;
    }

    slot.innerHTML = `
      <div class="vram-head">
        <div class="vram-head-left">
          <span class="vram-dot ${dotCls}" title="${escapeHtml(vram.warning || `${freeGb} GB libres de ${totalGb} GB`)}"></span>
          <span class="vram-title">GPU VRAM</span>
        </div>
        <span class="vram-compact-pill" title="VRAM libre">${noGpu ? "N/A" : `${freeGb}G`}</span>
        ${vram.active_owner ? `<span class="metric-chip">${escapeHtml(vram.active_owner)}</span>` : ""}
      </div>
      <div class="vram-reading">${noGpu ? "GPU no detectada" : `${freeGb} / ${totalGb} GB libres`}</div>
      <div class="vram-bar"><div class="vram-bar-fill ${barCls}" style="width:${usedPct}%"></div></div>
      ${competingHtml}
      <button id="btn-rail-evict" class="vram-evict-btn" type="button" ${this.state.busyEvicting ? "disabled" : ""}>
        ${this.state.busyEvicting ? "Liberando..." : "Liberar VRAM"}
      </button>
    `;
  }

  getSelectedVoice() {
    return (
      this.state.voices.find((v) => v.id === this.state.selectedVoiceId) ||
      this.state.voices[0] ||
      null
    );
  }

  renderSelectedVoice() {
    const v = this.getSelectedVoice();
    const pillAvatar = document.getElementById("voice-pill-avatar");
    const pillLabel = document.getElementById("voice-pill-label");
    const pillPackBadge = document.getElementById("voice-pill-pack-badge");
    const pillBadge = document.getElementById("voice-pill-badge");
    const inspAvatar = document.getElementById("insp-voice-avatar");
    const inspName = document.getElementById("insp-voice-name");
    const inspBadge = document.getElementById("insp-voice-badge");
    const inspSub = document.getElementById("insp-voice-sub");
    const prevBtn = document.getElementById("btn-insp-voice-preview");

    if (!v) {
      pillLabel.textContent = "Sin voces disponibles";
      inspName.textContent = "Sin voces";
      if (pillPackBadge) pillPackBadge.hidden = true;
      if (pillBadge) pillBadge.hidden = true;
      if (inspBadge) inspBadge.hidden = true;
      return;
    }

    const initial = (v.name || v.id || "V").trim().charAt(0).toUpperCase();
    const tone = avatarToneClass(v.id);
    const langBadge = formatLanguageBadge(v.language);
    const packInfo = formatVoicePackCounts(v);
    pillAvatar.textContent = initial;
    pillAvatar.className = `voice-avatar sm ${tone}`;
    inspAvatar.textContent = initial;
    inspAvatar.className = `voice-avatar ${tone}`;

    const subtitle = v.description
      ? v.description.slice(0, 48)
      : `${v.language} · ${formatSourceLabel(v.source)}`;
    pillLabel.textContent = v.name;
    inspName.textContent = v.name;
    inspSub.textContent = subtitle;

    if (pillPackBadge) {
      if (packInfo.isMultiStyle) {
        pillPackBadge.textContent = `${packInfo.styles} estilos · ${packInfo.reactions} reacciones`;
        pillPackBadge.hidden = false;
      } else {
        pillPackBadge.hidden = true;
      }
    }
    if (pillBadge) {
      pillBadge.textContent = langBadge;
      pillBadge.hidden = false;
    }
    if (inspBadge) {
      inspBadge.textContent = langBadge;
      inspBadge.hidden = false;
    }

    const previewUrl = `/api/voices/${encodeURIComponent(v.id)}/preview`;
    if (prevBtn) {
      const isPlaying =
        this.state.playingPreviewUrl === previewUrl && !this.previewAudio.paused;
      prevBtn.dataset.url = previewUrl;
      prevBtn.textContent = isPlaying ? "■" : "▶";
    }

    const menu = document.getElementById("voice-quick-menu");
    menu.innerHTML = this.state.voices
      .map(
        (voice) => `
          <button type="button" class="menu-item ${voice.id === v.id ? "active" : ""}" data-select-voice="${escapeHtml(voice.id)}">
            <span>${escapeHtml(voice.name)}</span>
            <span class="pill-accent-badge">${escapeHtml(formatLanguageBadge(voice.language))}</span>
          </button>
        `
      )
      .join("");

    this.renderTagPalettePopover();
  }

  applyVoiceTemperaturePreset(voiceId) {
    const rec = voiceId === "narrador_curiosidades_mx" ? 0.72 : 0.62;
    const t = Number(this.state.temperature);
    if (Math.abs(t - 0.62) < 0.005 || Math.abs(t - 0.72) < 0.005) {
      this.state.temperature = rec;
    }
    this.updateControlVisuals();
  }

  updateControlVisuals() {
    const setSlider = (id, min, max, val, labelId, fmt) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.value = val;
      const pct = ((Number(val) - min) / (max - min)) * 100;
      el.style.setProperty("--pct", `${pct.toFixed(1)}%`);
      const lbl = document.getElementById(labelId);
      if (lbl) lbl.textContent = fmt(Number(val));
    };

    const isVox = this.state.engine === "voxcpm2";
    document.querySelectorAll("[data-engine-only]").forEach((el) => {
      el.hidden = el.dataset.engineOnly !== this.state.engine;
    });
    document.querySelectorAll("[data-engine]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.engine === this.state.engine);
    });
    const railSub = document.getElementById("rail-brand-sub");
    if (railSub) {
      railSub.textContent = isVox
        ? "Estudio local · VoxCPM2"
        : "Estudio local · Qwen3-TTS";
    }
    const engineDesc = document.getElementById("engine-active-desc");
    if (engineDesc) {
      engineDesc.textContent = isVox
        ? "48 kHz nativo · Controlable, Clonación total y Diseño de Voz."
        : "24 kHz másterizado a 48 kHz · CUDA Graph + Batch GPU + LoRA.";
    }
    const tagNote = document.getElementById("autotag-engine-note");
    if (tagNote) {
      tagNote.textContent = isVox
        ? "En modo Controlable, VoxCPM2 usa las etiquetas como dirección emocional sobre el timbre clonado."
        : "Qwen3-TTS Base agrupa las 28 etiquetas en 4 clips reales: base, dramático, animado y susurro.";
    }

    setSlider("sld-temp", 0.40, 1.10, this.state.temperature, "val-temp", (v) => v.toFixed(2));
    setSlider("sld-voxcpm-cfg", 1.30, 3.00, this.state.voxcpmCfg, "val-voxcpm-cfg", (v) => v.toFixed(2));
    setSlider("sld-speed", 0.75, 1.25, this.state.speed, "val-speed", (v) => `${v.toFixed(2)}×`);

    document.querySelectorAll("[data-voxcpm-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.voxcpmMode === this.state.voxcpmMode);
    });
    const modeDesc = document.getElementById("voxcpm-mode-desc");
    if (modeDesc) {
      modeDesc.textContent =
        this.state.voxcpmMode === "ultimate"
          ? "Continuación fiel (prompt_wav + prompt_text) — copia cadencia y emoción exacta de la referencia e ignora etiquetas."
          : "Aísla el timbre y aplica etiquetas de actuación ([whisper], [dramatic], etc.).";
    }

    const qSteps = { fast: "8 pasos", studio: "10 pasos", ultra: "14 pasos" };
    const qLbl = document.getElementById("val-voxcpm-quality");
    if (qLbl) qLbl.textContent = qSteps[this.state.voxcpmQuality] || "10 pasos";
    document.querySelectorAll("[data-voxcpm-quality]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.voxcpmQuality === this.state.voxcpmQuality);
    });
    const chkDenoise = document.getElementById("chk-voxcpm-denoise");
    if (chkDenoise) chkDenoise.checked = Boolean(this.state.voxcpmDenoise);

    const chkCont = document.getElementById("chk-continuous-take");
    if (chkCont) chkCont.checked = this.state.continuousTake;
    const chkReact = document.getElementById("chk-reaction-sfx");
    if (chkReact) chkReact.checked = this.state.reactionSfx;

    const batchBlock = document.getElementById("batch-size-block");
    const batchVal = document.getElementById("val-batch-size");
    const batchDesc = document.getElementById("batch-size-desc");
    if (batchBlock) batchBlock.classList.remove("is-disabled");
    const unitWord = this.state.continuousTake
      ? (this.state.batchSize === 1 ? "toma" : "tomas")
      : (this.state.batchSize === 1 ? "frase" : "frases");
    if (batchVal) {
      batchVal.textContent = `${this.state.batchSize} ${unitWord} / lote`;
    }
    if (batchDesc) {
      batchDesc.textContent = "Lote de 3 con Talker+CP CUDA Graph (~4.8 GB en generación; pico ~6.0–6.8 GB en vocoder). Probá 4 si tenés VRAM libre.";
    }
    document.querySelectorAll("[data-batch-size]").forEach((btn) => {
      btn.disabled = false;
      btn.classList.toggle("active", Number(btn.dataset.batchSize) === this.state.batchSize);
    });

    document.getElementById("chk-master-enabled").checked = this.state.masterEnabled;
    document.getElementById("chk-keep-warm").checked = this.state.keepWarm;
    document.getElementById("inp-tts-seed").value = this.state.seed;
    document.getElementById("chk-force-regenerate").checked = this.state.forceRegenerate;

    this.renderModelStatus();
    this.updateLocalStudioMetrics();
  }

  updateLocalStudioMetrics() {
    const el = document.getElementById("studio-metrics");
    const editor = document.getElementById("tts-editor");
    if (!el || !editor) return;
    const text = editor.value || "";
    const chars = text.length;
    const words = this.state.parsedWordCount ?? countSpokenWords(text);
    const estSec = Math.max(0, Math.round(this.state.parsedEstSeconds || 0));
    const blocks = Math.max(0, this.state.parsedBlockCount || 0);
    const isContinuous = this.state.engine === "qwen3_tts" && this.state.continuousTake;
    const blocksLabel = isContinuous
      ? (blocks === 1 ? "toma continua" : "tomas continuas")
      : (blocks === 1 ? "frase" : "frases");
    el.textContent =
      `${chars.toLocaleString("es-AR")} caracteres · ${words.toLocaleString("es-AR")} palabras · ~${estSec} s · ${blocks} ${blocksLabel}`;
  }

  syncEditorVisuals() {
    const editor = document.getElementById("tts-editor");
    const backdrop = document.getElementById("tts-backdrop");
    const scrollWrap = document.getElementById("editor-scroll");
    const text = editor.value;

    // Preserve scroll position and compute exact wrapped height from the normal-flow
    // backdrop without ever collapsing textarea height to "auto" (fixes scroll-jump!).
    const prevScrollTop = scrollWrap ? scrollWrap.scrollTop : 0;
    backdrop.innerHTML = renderHighlightedText(text, this.state.tagCategoryByKey);
    const targetHeight = Math.max(380, backdrop.scrollHeight);
    if (editor.style.height !== `${targetHeight}px`) {
      editor.style.height = `${targetHeight}px`;
    }
    if (scrollWrap && scrollWrap.scrollTop !== prevScrollTop) {
      scrollWrap.scrollTop = prevScrollTop;
    }

    this.state.parsedWordCount = countSpokenWords(text);
    this.updateLocalStudioMetrics();
  }

  schedulePreviewParse() {
    clearTimeout(this.parseDebounce);
    this.parseDebounce = setTimeout(() => this.runPreviewParse(), 260);
  }

  async runPreviewParse() {
    const text = document.getElementById("tts-editor").value.trim();
    const nichePill = document.getElementById("tts-niche-pill");

    if (!text) {
      this.state.parsedWordCount = 0;
      this.state.parsedEstSeconds = 0;
      this.state.parsedBlockCount = 0;
      this.updateLocalStudioMetrics();
      nichePill.hidden = true;
      return;
    }

    try {
      const parsed = await apiJson("/api/tts/preview-parse", {
        method: "POST",
        body: JSON.stringify({
          text,
          niche: this.state.autoTagNiche,
          voice_id: this.state.selectedVoiceId,
          accent: "auto",
          engine: this.state.engine,
          continuous_take: this.state.engine === "qwen3_tts" && this.state.continuousTake,
          reaction_sfx: this.state.engine === "qwen3_tts" && this.state.reactionSfx,
        }),
      });
      this.state.detectedNicheId = parsed.niche;
      this.state.parsedWordCount = parsed.total_words;
      this.state.parsedEstSeconds = parsed.estimated_duration_sec;
      this.state.parsedBlockCount = parsed.phrases.length;
      this.updateLocalStudioMetrics();
      nichePill.hidden = false;
      nichePill.textContent = parsed.niche_name;
      this.updateMasterLufsLabel();
      if (!this.state.activeSpeech) {
        this.state.activePhrases = parsed.phrases;
      }
    } catch (_) {}
  }

  renderHistoryTab() {
    const slot = document.getElementById("history-list-slot");
    const badge = document.getElementById("history-count-badge");
    const allSpeeches = this.state.speeches;
    const q = stripAccentsLower(this.state.historySearchQuery || "").trim();

    badge.hidden = allSpeeches.length === 0;
    badge.textContent = String(allSpeeches.length);

    if (!allSpeeches.length) {
      slot.innerHTML = `<div class="empty-inline">Todavía no generaste discursos.<br/>Escribí tu texto y presioná <strong>Generar discurso</strong>.</div>`;
      return;
    }

    const list = q
      ? allSpeeches.filter((sp) => {
          const voice = this.state.voices.find((v) => v.id === sp.voice_id);
          const hay = stripAccentsLower(
            `${sp.title || ""} ${sp.raw_tagged_text || ""} ${sp.voice_id || ""} ${voice?.name || ""} ${sp.engine || ""} ${sp.niche || ""}`
          );
          return hay.includes(q);
        })
      : allSpeeches;

    if (!list.length) {
      slot.innerHTML = `<div class="empty-inline">Sin resultados para «${escapeHtml(this.state.historySearchQuery)}».</div>`;
      return;
    }

    slot.innerHTML = list
      .map((sp) => {
        const dlUrl = `/api/speeches/${encodeURIComponent(sp.id)}/export/wav`;
        const isPlaying =
          this.state.activeSpeech?.id === sp.id && !this.mainAudio.paused;
        const voice = this.state.voices.find((v) => v.id === sp.voice_id);
        const dlName = `${slugifyFilename(sp.title, sp.id)}.wav`;
        const isConfirming = this.state.confirmDeleteSpeechId === sp.id;
        const engineBadge = `<span class="metric-chip">${escapeHtml(formatEngineBadge(sp.engine))}</span>`;

        return `
          <article class="history-card">
            <div class="history-top">
              <div class="history-title">${escapeHtml(sp.title)}</div>
              <span class="metric-chip">${Number(sp.duration_seconds).toFixed(1)}s</span>
            </div>
            <div class="history-snippet">${escapeHtml(sp.raw_tagged_text)}</div>
            <div class="history-meta">
              ${engineBadge}
              <span class="soft-pill">${escapeHtml(voice ? voice.name : sp.voice_id)}</span>
              <span>${Number(sp.lufs).toFixed(1)} LUFS</span>
              <span>&middot;</span>
              <span>${formatRelTime(sp.created_at)}</span>
            </div>
            <div class="history-actions">
              <div class="history-actions-left">
                <button type="button" class="btn-mini" data-action="play-speech" data-speech-id="${escapeHtml(sp.id)}">
                  ${isPlaying ? "■ Pausar" : "▶ Escuchar"}
                </button>
                <button type="button" class="btn-mini" data-action="load-speech" data-speech-id="${escapeHtml(sp.id)}">
                  Cargar texto
                </button>
              </div>
              <div class="history-actions-right">
                <a class="btn-mini" href="${escapeHtml(dlUrl)}" download="${escapeHtml(dlName)}" title="Descargar WAV">⬇</a>
                ${
                  isConfirming
                    ? `<span class="confirm-inline">
                        <button type="button" class="btn-mini confirm-danger" data-action="confirm-delete-speech" data-speech-id="${escapeHtml(sp.id)}">Confirmar</button>
                        <button type="button" class="btn-mini" data-action="cancel-delete-speech">No</button>
                      </span>`
                    : `<button type="button" class="btn-mini danger" data-action="ask-delete-speech" data-speech-id="${escapeHtml(sp.id)}" title="Eliminar">×</button>`
                }
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  renderDock() {
    const dock = document.getElementById("player-dock");
    const progBox = document.getElementById("dock-progress");
    const playerBox = document.getElementById("dock-player");

    const job = this.state.activeJob;
    const isGenerating = job && (job.status === "queued" || job.status === "running");

    if (!isGenerating && !this.state.activeSpeech) {
      dock.hidden = true;
      return;
    }

    dock.hidden = false;

    if (isGenerating) {
      progBox.hidden = false;
      playerBox.hidden = true;
      const segs = Array.isArray(job.ready_segments) ? job.ready_segments : [];
      this.progressPreview.readySegs = segs;
      this.progressPreview.totalPhrases = Number(job.total_phrases) || 0;

      // Compute contiguous ready audio starting strictly at phrase #1
      const byIdx = new Map(segs.map((s) => [Number(s.index), s]));
      let contiguous = 0;
      let contiguousDurSec = 0;
      while (byIdx.has(contiguous + 1)) {
        contiguous += 1;
        contiguousDurSec += Number(byIdx.get(contiguous).duration_sec) || 0;
      }

      // Compute monotonic remaining ETA strictly from completed-batch throughput
      // (excludes model/LoRA load time and ticks smoothly down between GPU batches).
      const pp = this.progressPreview;
      const now = Date.now();
      const rawPhase = String(job.phase || "").toLowerCase();
      const isWarmupPhase =
        rawPhase.includes("descargando") ||
        rawPhase.includes("cargando") ||
        rawPhase.includes("preparando");
      const total = Number(job.total_phrases) || 0;
      const hits = Number(job.cache_hits) || 0;
      const doneNew = Number(job.synthesized_count) || 0;
      const remainingNew = Math.max(0, total - hits - doneNew);

      if (!isWarmupPhase && !pp.synthStartMs) {
        pp.synthStartMs = now;
        pp.lastSampleMs = now;
      }
      if (doneNew > pp.lastDoneNew) {
        const deltaDone = doneNew - pp.lastDoneNew;
        const sampleBase = pp.lastSampleMs || pp.synthStartMs || pp.jobStartMs || now;
        const deltaSec = Math.max(0.25, (now - sampleBase) / 1000);
        const batchRate = Math.min(20.0, Math.max(0.4, deltaSec / deltaDone));
        pp.emaSecPerNew =
          pp.emaSecPerNew === null ? batchRate : 0.55 * pp.emaSecPerNew + 0.45 * batchRate;
        pp.lastDoneNew = doneNew;
        pp.lastSampleMs = now;
        pp.estimatedEndMs = now + (remainingNew * pp.emaSecPerNew + 2.0) * 1000;
      }

      let remainingSec = null;
      if (remainingNew === 0) {
        remainingSec = 2;
      } else if (pp.estimatedEndMs !== null) {
        const rawRem = Math.max(0, Math.ceil((pp.estimatedEndMs - now) / 1000));
        remainingSec =
          pp.lastDisplayedSec !== null ? Math.min(rawRem, pp.lastDisplayedSec) : rawRem;
        pp.lastDisplayedSec = remainingSec;
      }

      // Resume waiting auto-preview without recursion if the next phrase arrived
      if (this.progressPreview.active && this.progressPreview.waiting) {
        const nextSeg = byIdx.get(this.progressPreview.nextIndex);
        if (nextSeg) {
          this.progressPreview.waiting = false;
          this.progressAudio.src = nextSeg.audio_url;
          this.progressAudio.play().catch(() => this.stopProgressPreview(true));
        }
      }

      // Auto-start progressive playback ONCE when ready audio covers the remaining generation time
      if (
        !this.progressPreview.started &&
        !this.progressPreview.active &&
        contiguous >= 1 &&
        remainingSec !== null &&
        contiguousDurSec + 1.0 >= remainingSec
      ) {
        const firstSeg = byIdx.get(1);
        if (firstSeg) {
          if (!this.mainAudio.paused) this.mainAudio.pause();
          if (!this.previewAudio.paused) this.previewAudio.pause();
          this.progressPreview.started = true;
          this.progressPreview.active = true;
          this.progressPreview.waiting = false;
          this.progressPreview.nextIndex = 1;
          this.progressAudio.src = firstSeg.audio_url;
          this.progressAudio.play().catch(() => {
            this.progressPreview.active = false;
          });
        }
      }

      let statusLabel;
      if (rawPhase.includes("descargando") || rawPhase.includes("cargando")) {
        statusLabel = job.phase;
      } else if (remainingNew === 0) {
        statusLabel = "Masterizando audio… ~2 s";
      } else if (remainingSec !== null) {
        statusLabel =
          remainingSec >= 1 ? `Generando… ~${remainingSec} s restantes` : "Generando… casi listo";
      } else {
        statusLabel = "Generando… calculando tiempo";
      }

      document.getElementById("dock-phase-text").textContent = statusLabel;
      document.getElementById("dock-percent-text").textContent = `${job.percent || 0}%`;
      document.getElementById("dock-progress-fill").style.width = `${job.percent || 0}%`;
      if (this.progressPreview.active) {
        this.updateLiveScrubBar();
      } else {
        const liveRow = document.getElementById("dock-live-scrub");
        if (liveRow) liveRow.hidden = true;
      }
      return;
    }

    const liveRow = document.getElementById("dock-live-scrub");
    if (liveRow) liveRow.hidden = true;
    progBox.hidden = true;
    playerBox.hidden = false;

    const sp = this.state.activeSpeech;
    document.getElementById("dock-speech-title").textContent = sp.title;
    const cs = this.state.lastCacheStats;
    const cacheBadge =
      cs && cs.speechId === sp.id && cs.cacheHits > 0
        ? cs.synthesizedCount === 0
          ? `<span class="metric-chip cache">${cs.cacheHits} en caché · 0 VRAM</span>`
          : `<span class="metric-chip cache">${cs.cacheHits} en caché · ${cs.synthesizedCount} nuevas</span>`
        : "";
    const engineChip = `<span class="metric-chip">${escapeHtml(formatEngineBadge(sp.engine))}</span>`;
    document.getElementById("dock-metrics-badges").innerHTML = `
      ${engineChip}
      ${cacheBadge}
      <span class="metric-chip">48 kHz</span>
      <span class="metric-chip ok">${Number(sp.lufs).toFixed(1)} LUFS</span>
      <span class="metric-chip">${Math.round(sp.wpm)} WPM</span>
    `;

    const baseSlug = slugifyFilename(sp.title, sp.id);
    const encId = encodeURIComponent(sp.id);
    const setExport = (elId, fmt, filename) => {
      const a = document.getElementById(elId);
      if (!a) return;
      a.href = `/api/speeches/${encId}/export/${fmt}`;
      a.download = filename;
    };
    setExport("link-dl-wav", "wav", `${baseSlug}.wav`);
    setExport("link-dl-mp3", "mp3", `${baseSlug}.mp3`);
    setExport("link-dl-srt", "srt", `${baseSlug}.srt`);
    setExport("link-dl-vtt", "vtt", `${baseSlug}.vtt`);
    setExport("link-dl-json", "json", `${baseSlug}_captions.json`);

    this.renderActingBreakdown();
  }

  getCaptionSegmentForPhrase(phrase, fallbackIdx) {
    const segs = this.state.activeCaptions || [];
    if (!segs.length) return null;
    return segs.find((s) => Number(s.id) === Number(phrase.index)) || segs[fallbackIdx] || null;
  }

  highlightPlayingBreakdownRow(currentSec) {
    const container = document.getElementById("acting-breakdown");
    if (!container || container.hidden) return;
    const rows = container.querySelectorAll(".breakdown-row[data-seg-start]");
    for (const row of rows) {
      const start = Number(row.dataset.segStart);
      const end = Number(row.dataset.segEnd);
      const isActive =
        !this.mainAudio.paused &&
        Number.isFinite(start) &&
        Number.isFinite(end) &&
        currentSec >= start - 0.03 &&
        currentSec <= end + 0.05;
      row.classList.toggle("playing", isActive);
    }
  }

  renderActingBreakdown() {
    const el = document.getElementById("acting-breakdown");
    const phrases = this.state.activePhrases || [];
    if (!phrases.length) {
      el.innerHTML = `<div class="muted" style="font-size:12px;">Sin desglose disponible.</div>`;
      return;
    }
    const hasSpeech = Boolean(this.state.activeSpeech);
    const anyRerolling = this.state.rerollingPhraseIndex !== null;

    el.innerHTML = phrases
      .map((p, idx) => {
        const seg = this.getCaptionSegmentForPhrase(p, idx);
        const startSec = seg ? Number(seg.start) : null;
        const endSec = seg ? Number(seg.end) : null;
        const isRerollingThis = this.state.rerollingPhraseIndex === p.index;
        const tagsHtml = (p.tags || []).length
          ? p.tags.map((t) => `<span class="tag-badge-mini">[${escapeHtml(t)}]</span>`).join("")
          : `<span class="metric-chip">narrador</span>`;
        const styleBadge = p.resolved_style
          ? `<span class="style-chip-mini">Estilo: ${escapeHtml(p.resolved_style)}</span>`
          : "";
        const reactBadge = p.resolved_reaction
          ? `<span class="reaction-chip-mini">Reacción: ${escapeHtml(p.resolved_reaction)}</span>`
          : "";
        const gainBadge =
          Math.abs(p.gain_db || 0) >= 0.1
            ? `<span class="metric-chip">${p.gain_db > 0 ? "+" : ""}${Number(p.gain_db).toFixed(1)} dB</span>`
            : "";
        const seekPill =
          startSec !== null && Number.isFinite(startSec)
            ? `<button type="button" class="btn-seek-pill" data-action="seek-phrase" data-seek-sec="${startSec.toFixed(3)}" title="Saltar a esta frase">▶ ${formatClock(startSec)}</button>`
            : "";
        const rerollBtn = hasSpeech
          ? `<button type="button" class="btn-mini btn-reroll-phrase" data-action="reroll-phrase" data-phrase-index="${p.index}" ${anyRerolling ? "disabled" : ""} title="Re-tomar solo esta frase con nueva semilla">${isRerollingThis ? `<span class="spinner"></span> Re-tomando...` : `↻ Re-tomar`}</button>`
          : "";
        const dataAttrs =
          startSec !== null && endSec !== null
            ? `data-seg-start="${startSec.toFixed(3)}" data-seg-end="${endSec.toFixed(3)}"`
            : "";
        return `
          <div class="breakdown-row" data-phrase-index="${p.index}" ${dataAttrs}>
            <div class="breakdown-top">
              <div class="breakdown-tags">
                ${seekPill}
                <strong>#${p.index}</strong>
                ${tagsHtml}
                ${styleBadge}
                ${reactBadge}
                ${gainBadge}
              </div>
              <div class="breakdown-right">
                <span class="muted" style="font-size:11px;">Pausa: ${p.pause_after_ms} ms</span>
                ${rerollBtn}
              </div>
            </div>
            <div>${escapeHtml(p.spoken_text)}</div>
            ${p.compiled_instruct ? `<div class="breakdown-instruct">${escapeHtml(p.compiled_instruct)}</div>` : ""}
          </div>
        `;
      })
      .join("");
    this.highlightPlayingBreakdownRow(this.mainAudio.currentTime || 0);
  }

  renderVoicesView() {
    document.getElementById("voices-total-pill").textContent = `${this.state.voices.length} voces`;
    const grid = document.getElementById("voices-grid-slot");
    grid.innerHTML = this.state.voices
      .map((v) => {
        const previewUrl = `/api/voices/${encodeURIComponent(v.id)}/preview`;
        const isPlaying =
          this.state.playingPreviewUrl === previewUrl && !this.previewAudio.paused;
        const isSelected = v.id === this.state.selectedVoiceId;
        const isConfirming = this.state.confirmDeleteVoiceId === v.id;
        const initial = (v.name || v.id).charAt(0).toUpperCase();
        const packInfo = formatVoicePackCounts(v);
        const packBadge = packInfo.isMultiStyle
          ? `<div class="voice-pack-badge">Multi-Estilo · ${packInfo.styles} estilos · ${packInfo.reactions} reacciones</div>`
          : "";
        const loraBadge = v.lora_adapter_path
          ? `<span class="voice-lora-badge">LoRA activo</span>`
          : "";
        return `
          <article class="voice-vault-card ${isSelected ? "active" : ""}">
            <div class="voice-vault-top">
              <div class="selector-card-left">
                <span class="voice-avatar ${avatarToneClass(v.id)}">${escapeHtml(initial)}</span>
                <div style="min-width:0;">
                  <div class="selector-title-row">
                    <span class="selector-title">${escapeHtml(v.name)}</span>
                    <span class="pill-accent-badge">${escapeHtml(formatLanguageBadge(v.language))}</span>
                    ${loraBadge}
                  </div>
                  <div class="selector-sub">${escapeHtml(v.id)} · ${escapeHtml(formatSourceLabel(v.source))}</div>
                </div>
              </div>
            </div>
            ${packBadge}
            ${v.description ? `<div class="muted" style="font-size:12px;">${escapeHtml(v.description)}</div>` : ""}
            ${v.instruct ? `<div class="breakdown-instruct">${escapeHtml(v.instruct)}</div>` : ""}
            <div class="voice-vault-actions">
              <button type="button" class="btn-subtle sm" data-action="preview-voice" data-url="${escapeHtml(previewUrl)}">
                ${isPlaying ? "■ Detener" : "▶ Escuchar"}
              </button>
              <button type="button" class="btn-black sm" data-action="use-voice" data-voice-id="${escapeHtml(v.id)}">
                ${isSelected ? "Voz activa" : "Usar"}
              </button>
              <button type="button" class="btn-subtle sm" data-action="open-voice-pack" data-voice-id="${escapeHtml(v.id)}">
                Estilos y Reacciones
              </button>
              <button type="button" class="btn-mini" data-action="edit-voice" data-voice-id="${escapeHtml(v.id)}">
                Editar
              </button>
              ${
                isConfirming
                  ? `<span class="confirm-inline">
                      <button type="button" class="btn-mini confirm-danger" data-action="confirm-delete-voice" data-voice-id="${escapeHtml(v.id)}">Confirmar</button>
                      <button type="button" class="btn-mini" data-action="cancel-delete-voice">No</button>
                    </span>`
                  : `<button type="button" class="btn-mini danger" data-action="ask-delete-voice" data-voice-id="${escapeHtml(v.id)}">Eliminar</button>`
              }
            </div>
          </article>
        `;
      })
      .join("");

    // Picker modal with accurate ▶ / ■ toggle too!
    const pickerList = document.getElementById("voice-picker-list");
    pickerList.innerHTML = this.state.voices
      .map((v) => {
        const previewUrl = `/api/voices/${encodeURIComponent(v.id)}/preview`;
        const isPlaying =
          this.state.playingPreviewUrl === previewUrl && !this.previewAudio.paused;
        const isSelected = v.id === this.state.selectedVoiceId;
        const initial = (v.name || v.id).charAt(0).toUpperCase();
        const packInfo = formatVoicePackCounts(v);
        const packChip = packInfo.isMultiStyle
          ? `<span class="style-chip-mini">Multi-Estilo · ${packInfo.styles}/${packInfo.reactions}</span>`
          : "";
        const loraChip = v.lora_adapter_path
          ? `<span class="voice-lora-badge">LoRA activo</span>`
          : "";
        return `
          <div class="picker-row ${isSelected ? "active" : ""}" data-pick-voice="${escapeHtml(v.id)}">
            <div class="selector-card-left">
              <span class="voice-avatar ${avatarToneClass(v.id)}">${escapeHtml(initial)}</span>
              <div class="picker-card-body">
                <div class="selector-title-row">
                  <span class="selector-title">${escapeHtml(v.name)}</span>
                  <span class="pill-accent-badge">${escapeHtml(formatLanguageBadge(v.language))}</span>
                  ${packChip}
                  ${loraChip}
                </div>
                <div class="selector-sub" title="${escapeHtml(v.description || "")}">${escapeHtml(v.description || `${v.language} · ${formatSourceLabel(v.source)}`)}</div>
              </div>
            </div>
            <div class="picker-row-actions">
              <button type="button" class="btn-mini" data-action="preview-voice" data-url="${escapeHtml(previewUrl)}">${isPlaying ? "■" : "▶"}</button>
              ${isSelected ? `<span class="status-pill ok">Activa</span>` : `<span class="btn-mini">Elegir</span>`}
            </div>
          </div>
        `;
      })
      .join("");

    this.renderLoraActiveBanner();
    if (this.state.packModalVoiceId && !document.getElementById("modal-voice-pack").hidden) {
      this.renderVoicePackModal();
    }
  }

  renderLoraActiveBanner() {
    const banner = document.getElementById("lora-active-banner");
    if (!banner) return;
    const job = this.state.activeLoraJob;
    if (!job || !["queued", "running"].includes(job.status)) {
      banner.hidden = true;
      banner.innerHTML = "";
      return;
    }
    banner.hidden = false;
    banner.innerHTML = `
      <div class="lora-banner-top">
        <span><strong>Entrenando LoRA:</strong> ${escapeHtml(job.voice_name || job.voice_id)} · ${escapeHtml(job.phase || "Procesando...")}</span>
        <div class="lora-banner-right">
          <span class="lora-pct">${Math.round(job.percent || 0)}%</span>
          <button type="button" class="btn-mini danger" data-action="cancel-lora-job" data-job-id="${escapeHtml(job.job_id)}">Cancelar</button>
        </div>
      </div>
      <div class="lora-progress-track"><div class="lora-progress-fill" style="width:${Math.min(100, Math.max(2, Math.round(job.percent || 0)))}%"></div></div>
    `;
  }

  startLoraPolling(job) {
    if (!job || !job.job_id) return;
    this.state.activeLoraJob = job;
    if (this.state.loraPollTimer) {
      clearTimeout(this.state.loraPollTimer);
      this.state.loraPollTimer = null;
    }
    this.renderLoraActiveBanner();
    if (this.state.packModalVoiceId && !document.getElementById("modal-voice-pack").hidden) {
      this.renderVoicePackModal();
    }
    const poll = async () => {
      try {
        const updated = await apiJson(`/api/lora/jobs/${encodeURIComponent(job.job_id)}`);
        this.state.activeLoraJob = updated;
        this.renderLoraActiveBanner();
        if (this.state.packModalVoiceId && !document.getElementById("modal-voice-pack").hidden) {
          this.renderVoicePackModal();
        }
        if (updated.status === "completed") {
          this.state.voices = await apiJson("/api/voices");
          this.state.activeLoraJob = null;
          this.renderLoraActiveBanner();
          this.renderSelectedVoice();
          this.renderVoicesView();
          const mins = updated.audio_minutes ? ` · ${updated.audio_minutes} min` : "";
          const clips = updated.clips_count ? `${updated.clips_count} clips${mins}` : "listo";
          showToast(`LoRA de "${updated.voice_name}" listo (${clips})`, "ok");
          return;
        }
        if (updated.status === "failed") {
          this.state.activeLoraJob = null;
          this.renderLoraActiveBanner();
          this.renderVoicesView();
          showToast(`Error entrenando LoRA: ${updated.error || updated.phase}`, "error");
          return;
        }
        if (updated.status === "cancelled") {
          this.state.activeLoraJob = null;
          this.renderLoraActiveBanner();
          this.renderVoicesView();
          showToast("Entrenamiento LoRA cancelado", "info");
          return;
        }
        this.state.loraPollTimer = setTimeout(poll, 2000);
      } catch (err) {
        this.state.loraPollTimer = setTimeout(poll, 3500);
      }
    };
    this.state.loraPollTimer = setTimeout(poll, 1500);
  }

  async uploadVoiceLoraFile(voiceId, file) {
    if (!voiceId || !file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      showToast("El archivo supera el límite de 1.5 GB.", "error");
      return;
    }
    try {
      showToast("Subiendo archivo y extrayendo audio para entrenar LoRA...", "info");
      const params = new URLSearchParams({ filename: file.name || "media.mp4" });
      const job = await apiStreamFile(
        `/api/voices/${encodeURIComponent(voiceId)}/lora/train-file?${params.toString()}`,
        file
      );
      this.startLoraPolling(job);
      showToast("Entrenamiento LoRA iniciado (~2–4 min en GPU)", "ok");
    } catch (err) {
      showToast(`Error iniciando LoRA: ${err.message}`, "error");
    }
  }

  openVoicePackModal(voiceId) {
    this.state.packModalVoiceId = voiceId;
    this.renderVoicePackModal();
    document.getElementById("modal-voice-pack").hidden = false;
  }

  renderVoicePackModal() {
    const v = this.state.voices.find((x) => x.id === this.state.packModalVoiceId);
    const body = document.getElementById("voice-pack-body");
    if (!v || !body) return;

    document.getElementById("pack-modal-title").textContent = `Estilos y Reacciones — ${v.name}`;
    const packInfo = formatVoicePackCounts(v);
    document.getElementById("pack-modal-sub").textContent =
      `${packInfo.styles}/4 estilos · ${packInfo.reactions}/3 reacciones · Transcripción automática Whisper (0 VRAM)`;

    const stylesHtml = VOICE_STYLE_DEFS.map((def) => {
      const clip = v.styles?.[def.key];
      const configured = Boolean(clip && clip.wav_path);
      const previewUrl = `/api/voices/${encodeURIComponent(v.id)}/styles/${encodeURIComponent(def.key)}/preview`;
      const isPlaying = this.state.playingPreviewUrl === previewUrl && !this.previewAudio.paused;
      const busy = this.state.packBusySlot === `style:${def.key}`;
      const isRecThis =
        this.state.micRecordingTarget?.mode === "pack" &&
        this.state.micRecordingTarget?.kind === "style" &&
        this.state.micRecordingTarget?.voiceId === v.id &&
        this.state.micRecordingTarget?.key === def.key;
      const otherRec = Boolean(this.state.micRecordingTarget) && !isRecThis;
      return `
        <div class="pack-row ${configured ? "configured" : ""}">
          <div class="pack-row-info">
            <div class="pack-row-top">
              <span class="pack-row-name">${escapeHtml(def.label)}</span>
              <span class="status-pill ${configured ? "ok" : ""}">${configured ? "Configurado" : "Sin clip"}</span>
            </div>
            <div class="pack-row-ref">${escapeHtml(configured && clip.ref_text ? `«${clip.ref_text}»` : def.hint)}</div>
          </div>
          <div class="pack-row-actions">
            ${configured ? `<button type="button" class="btn-mini" data-action="preview-voice" data-url="${escapeHtml(previewUrl)}" title="Escuchar">${isPlaying ? "■" : "▶"}</button>` : ""}
            <button type="button" class="btn-subtle sm btn-pack-mic ${isRecThis ? "recording" : ""}" data-action="record-pack-style" data-voice-id="${escapeHtml(v.id)}" data-style-key="${escapeHtml(def.key)}" ${busy || otherRec ? "disabled" : ""} title="Grabar estilo directo desde tu micrófono">
              ${isRecThis ? `<span class="rec-dot"></span>■ <span class="rec-timer">${formatRecClock(this.state.micElapsedSec)}</span>` : `🎙 Grabar`}
            </button>
            <button type="button" class="btn-subtle sm" data-action="upload-pack-style" data-voice-id="${escapeHtml(v.id)}" data-style-key="${escapeHtml(def.key)}" ${busy || Boolean(this.state.micRecordingTarget) ? "disabled" : ""}>
              ${busy ? "Subiendo..." : "Subir Audio/Video"}
            </button>
            ${configured ? `<button type="button" class="btn-mini danger" data-action="delete-pack-style" data-voice-id="${escapeHtml(v.id)}" data-style-key="${escapeHtml(def.key)}">Quitar</button>` : ""}
          </div>
        </div>
      `;
    }).join("");

    const reactionsHtml = VOICE_REACTION_DEFS.map((def) => {
      const wavPath = v.reactions?.[def.key];
      const configured = Boolean(wavPath);
      const previewUrl = `/api/voices/${encodeURIComponent(v.id)}/reactions/${encodeURIComponent(def.key)}/preview`;
      const isPlaying = this.state.playingPreviewUrl === previewUrl && !this.previewAudio.paused;
      const busy = this.state.packBusySlot === `reaction:${def.key}`;
      const isRecThis =
        this.state.micRecordingTarget?.mode === "pack" &&
        this.state.micRecordingTarget?.kind === "reaction" &&
        this.state.micRecordingTarget?.voiceId === v.id &&
        this.state.micRecordingTarget?.key === def.key;
      const otherRec = Boolean(this.state.micRecordingTarget) && !isRecThis;
      return `
        <div class="pack-row ${configured ? "configured" : ""}">
          <div class="pack-row-info">
            <div class="pack-row-top">
              <span class="pack-row-name">${escapeHtml(def.label)}</span>
              <span class="status-pill ${configured ? "ok" : ""}">${configured ? "Configurado" : "Sin clip"}</span>
            </div>
            <div class="pack-row-ref">${escapeHtml(def.hint)}</div>
          </div>
          <div class="pack-row-actions">
            ${configured ? `<button type="button" class="btn-mini" data-action="preview-voice" data-url="${escapeHtml(previewUrl)}" title="Escuchar">${isPlaying ? "■" : "▶"}</button>` : ""}
            <button type="button" class="btn-subtle sm btn-pack-mic ${isRecThis ? "recording" : ""}" data-action="record-pack-reaction" data-voice-id="${escapeHtml(v.id)}" data-reaction-key="${escapeHtml(def.key)}" ${busy || otherRec ? "disabled" : ""} title="Grabar reacción directo desde tu micrófono">
              ${isRecThis ? `<span class="rec-dot"></span>■ <span class="rec-timer">${formatRecClock(this.state.micElapsedSec)}</span>` : `🎙 Grabar`}
            </button>
            <button type="button" class="btn-subtle sm" data-action="upload-pack-reaction" data-voice-id="${escapeHtml(v.id)}" data-reaction-key="${escapeHtml(def.key)}" ${busy || Boolean(this.state.micRecordingTarget) ? "disabled" : ""}>
              ${busy ? "Subiendo..." : "Subir Audio/Video"}
            </button>
            ${configured ? `<button type="button" class="btn-mini danger" data-action="delete-pack-reaction" data-voice-id="${escapeHtml(v.id)}" data-reaction-key="${escapeHtml(def.key)}">Quitar</button>` : ""}
          </div>
        </div>
      `;
    }).join("");

    const hasLora = Boolean(v.lora_adapter_path);
    const activeJob = this.state.activeLoraJob;
    const isTrainingThis =
      activeJob &&
      activeJob.voice_id === v.id &&
      ["queued", "running"].includes(activeJob.status);
    const otherTraining =
      activeJob &&
      activeJob.voice_id !== v.id &&
      ["queued", "running"].includes(activeJob.status);

    const loraSectionHtml = `
      <section class="pack-section">
        <div class="pack-section-head">
          <span class="pack-section-title">Entrenamiento LoRA (Voz propia)</span>
          <span class="status-pill ${hasLora ? "ok" : ""}">${hasLora ? "LoRA activo" : "Base puro"}</span>
        </div>
        <div class="lora-train-box">
          <div class="pack-row-ref">Subí 5+ min de audio o video (MP4/MOV/MP3/WAV) con voz limpia y emociones reales (sin música). Extrae el audio solo y entrena ~70 MB en GPU.</div>
          ${
            isTrainingThis
              ? `<div class="lora-job-inline">
                  <div class="lora-banner-top">
                    <span>${escapeHtml(activeJob.phase || "Entrenando...")}</span>
                    <div class="lora-banner-right">
                      <span class="lora-pct">${Math.round(activeJob.percent || 0)}%</span>
                      <button type="button" class="btn-mini danger" data-action="cancel-lora-job" data-job-id="${escapeHtml(activeJob.job_id)}">Cancelar</button>
                    </div>
                  </div>
                  <div class="lora-progress-track"><div class="lora-progress-fill" style="width:${Math.min(100, Math.max(2, Math.round(activeJob.percent || 0)))}%"></div></div>
                </div>`
              : `<div class="pack-row-actions">
                  <button type="button" class="btn-black sm" data-action="train-voice-lora" data-voice-id="${escapeHtml(v.id)}" ${otherTraining ? "disabled" : ""}>Entrenar LoRA (5+ min)</button>
                  ${hasLora ? `<button type="button" class="btn-mini danger" data-action="delete-voice-lora" data-voice-id="${escapeHtml(v.id)}">Quitar LoRA</button>` : ""}
                </div>`
          }
        </div>
      </section>
    `;

    body.innerHTML = `
      ${loraSectionHtml}
      <section class="pack-section">
        <div class="pack-section-head">
          <span class="pack-section-title">Estilos de actuación</span>
          <span class="pack-section-hint">Auto-transcripción ICL con Whisper (0 VRAM)</span>
        </div>
        ${stylesHtml}
      </section>
      <section class="pack-section">
        <div class="pack-section-head">
          <span class="pack-section-title">Reacciones reales de esta voz</span>
          <span class="pack-section-hint">Se ensamblan automáticamente con 75 ms de respiro natural</span>
        </div>
        ${reactionsHtml}
      </section>
    `;
  }

  renderDoctorView() {
    const warnSlot = document.getElementById("doctor-warning-slot");
    const slot = document.getElementById("doctor-grid-slot");
    const doc = this.state.doctor;
    if (!doc) return;

    warnSlot.innerHTML = doc.vram?.warning
      ? `<div class="doctor-warning-banner">⚠ ${escapeHtml(doc.vram.warning)}</div>`
      : "";

    const whisperList = (doc.faster_whisper?.discovered_models || []).length
      ? doc.faster_whisper.discovered_models
          .map((m) => `${m.size} (${m.path})`)
          .join(" | ")
      : "0 modelos locales (alineador proporcional 0-VRAM activo)";

    const q3 = doc.qwen3_tts || {};
    const v2 = doc.voxcpm2 || {};

    const competingApps = Array.isArray(doc.vram?.competing_apps)
      ? doc.vram.competing_apps
      : [];
    const competingLabel = competingApps.length
      ? competingApps.join(", ")
      : "Ninguna detectada";

    slot.innerHTML = `
      <article class="doctor-card">
        <h3>GPU VRAM</h3>
        <div class="doctor-kv"><span>Total</span><strong>${doc.vram.total_mb} MB</strong></div>
        <div class="doctor-kv"><span>Libre</span><strong>${doc.vram.free_mb} MB</strong></div>
        <div class="doctor-kv"><span>Usada</span><strong>${doc.vram.used_mb} MB</strong></div>
        <div class="doctor-kv"><span>Motor en VRAM</span><strong>${escapeHtml(doc.vram.active_owner || "Libre")}</strong></div>
        <div class="doctor-kv"><span>Otras apps en GPU</span><strong>${escapeHtml(competingLabel)}</strong></div>
        <div class="doctor-kv"><span>Presupuesto GPU</span><strong>${doc.vram.free_mb >= 4500 || doc.vram.active_owner ? "OK" : "VRAM baja"}</strong></div>
      </article>
      <article class="doctor-card">
        <h3>Qwen3-TTS 1.7B</h3>
        <div class="doctor-kv"><span>Offline Ready</span><strong>${q3.offline_ready ? "Sí (100% Offline)" : "No"}</strong></div>
        <div class="doctor-kv"><span>CUDA Graph</span><strong>Talker + CP (cuDNN SDPA)</strong></div>
        <div class="doctor-kv"><span>Batch GPU Paralelo</span><strong>Activo (lotes 1–4)</strong></div>
        <div class="doctor-kv"><span>Python CUDA Venv</span><strong>${q3.venv_python_exists ? "OK" : "Falta"}</strong></div>
        <div class="doctor-kv"><span>Worker</span><strong>${q3.worker_script_exists ? "qwen3_tts_worker.py" : "Falta"}</strong></div>
        <div class="doctor-kv"><span>Snapshot local</span><strong>${escapeHtml(q3.snapshot_dir || "No encontrado")}</strong></div>
      </article>
      <article class="doctor-card">
        <h3>VoxCPM2 48kHz</h3>
        <div class="doctor-kv"><span>Offline Ready</span><strong>${v2.offline_ready ? "Sí (100% Offline)" : "No"}</strong></div>
        <div class="doctor-kv"><span>SDPA KV-Slice Patch</span><strong>${v2.sdpa_kv_slice_patched ? "Activo" : "No"}</strong></div>
        <div class="doctor-kv"><span>Fast Prompt Cache</span><strong>${v2.fast_worker_active ? "voxcpm2_fast_worker.py" : "Legacy"}</strong></div>
        <div class="doctor-kv"><span>Python CUDA Venv</span><strong>${v2.venv_python_exists ? "OK" : "Falta"}</strong></div>
        <div class="doctor-kv"><span>Venv detectado</span><strong>${escapeHtml(v2.venv_python_path || "No encontrado")}</strong></div>
        <div class="doctor-kv"><span>Snapshot local</span><strong>${escapeHtml(v2.snapshot_dir || "No encontrado")}</strong></div>
      </article>
      <article class="doctor-card">
        <h3>Audio, Whisper y Base de Datos</h3>
        <div class="doctor-kv"><span>FFmpeg</span><strong>${doc.ffmpeg.available ? "Disponible" : "Falta"}</strong></div>
        <div class="doctor-kv"><span>Time-stretch</span><strong>WSOLA atempo (limpio)</strong></div>
        <div class="doctor-kv"><span>Faster-Whisper</span><strong>${escapeHtml(whisperList)}</strong></div>
        <div class="doctor-kv"><span>Playbooks (${doc.playbooks.count})</span><strong>${escapeHtml(doc.playbooks.ids.join(", "))}</strong></div>
        <div class="doctor-kv"><span>Voces en Vault</span><strong>${doc.voices.count}</strong></div>
        <div class="doctor-kv"><span>studio.db</span><strong>${escapeHtml(doc.studio_db_path)}</strong></div>
      </article>
    `;
  }

  // ── CARET-ANCHORED '[' AUTOCOMPLETE ───────────────────────────────────────

  positionAutocompleteAtCaret(caretPos) {
    const editor = document.getElementById("tts-editor");
    const mirror = document.getElementById("tts-caret-mirror");
    const pop = document.getElementById("tag-autocomplete");
    if (!mirror || !pop) return;

    const beforeText = editor.value.slice(0, caretPos);
    mirror.innerHTML = `${escapeHtml(beforeText)}<span id="caret-marker">\u200b</span>`;
    const marker = mirror.querySelector("#caret-marker");
    if (!marker) return;

    const rect = marker.getBoundingClientRect();
    const popWidth = Math.min(368, window.innerWidth - 24);
    const popMaxH = 276;
    const spaceBelow = window.innerHeight - rect.bottom - 16;
    const top =
      spaceBelow >= 170
        ? Math.min(window.innerHeight - 160, rect.bottom + 6)
        : Math.max(16, rect.top - popMaxH - 6);
    const left = Math.max(12, Math.min(rect.left, window.innerWidth - popWidth - 12));

    pop.style.top = `${Math.round(top)}px`;
    pop.style.left = `${Math.round(left)}px`;
  }

  updateTagAutocomplete() {
    const editor = document.getElementById("tts-editor");
    const pop = document.getElementById("tag-autocomplete");
    const pos = editor.selectionStart;
    const before = editor.value.slice(0, pos);
    const openIdx = before.lastIndexOf("[");
    const closeIdx = before.lastIndexOf("]");

    if (openIdx === -1 || closeIdx > openIdx || pos - openIdx > 24) {
      this.closeAutocomplete();
      return;
    }

    const query = stripAccentsLower(before.slice(openIdx + 1));
    const matches = this.state.tags.filter((t) => {
      if (!query) return true;
      return (
        stripAccentsLower(t.canonical).includes(query) ||
        stripAccentsLower(t.label_es).includes(query) ||
        (t.aliases || []).some((a) => stripAccentsLower(a).includes(query))
      );
    });

    if (!matches.length) {
      this.closeAutocomplete();
      return;
    }

    this.state.acOpen = true;
    this.state.acItems = matches.slice(0, 10);
    this.state.acIndex = Math.min(this.state.acIndex, this.state.acItems.length - 1);
    this.state.acStartPos = openIdx;

    pop.hidden = false;
    pop.innerHTML = this.state.acItems
      .map((t, i) => {
        const tok = t.example_token || `[${t.canonical}]`;
        const cat = t.category || "acting";
        return `
          <button type="button" class="ac-item ${i === this.state.acIndex ? "selected active" : ""}" data-ac-idx="${i}">
            <span class="ac-tag cat-${escapeHtml(cat)}">${escapeHtml(tok)}</span>
            <span class="ac-desc">${escapeHtml(t.label_es)} — ${escapeHtml(t.description_es)}</span>
          </button>
        `;
      })
      .join("");
    this.positionAutocompleteAtCaret(openIdx);
  }

  updateAutocompleteHighlight() {
    const pop = document.getElementById("tag-autocomplete");
    if (!pop || pop.hidden) return;
    const nodes = pop.querySelectorAll(".ac-item");
    let activeEl = null;
    nodes.forEach((node, idx) => {
      const isActive = idx === this.state.acIndex;
      node.classList.toggle("selected", isActive);
      node.classList.toggle("active", isActive);
      if (isActive) activeEl = node;
    });
    if (activeEl && typeof activeEl.scrollIntoView === "function") {
      activeEl.scrollIntoView({ block: "nearest" });
    }
  }

  closeAutocomplete() {
    this.state.acOpen = false;
    document.getElementById("tag-autocomplete").hidden = true;
  }

  findEnclosingTagBounds(text, pos) {
    // If caret sits anywhere inside an existing `[...]`, return `{ start, end }` covering the full tag.
    const open = text.lastIndexOf("[", Math.max(0, pos - 1));
    if (open === -1) return null;
    const betweenOpenAndCaret = text.slice(open + 1, pos);
    if (betweenOpenAndCaret.includes("]") || betweenOpenAndCaret.includes("\n")) return null;
    const close = text.indexOf("]", pos);
    if (close === -1) return null;
    const betweenCaretAndClose = text.slice(pos, close);
    if (betweenCaretAndClose.includes("[") || betweenCaretAndClose.includes("\n")) return null;
    if (close - open > 64) return null;
    return { start: open, end: close + 1 };
  }

  applyAutocomplete(index) {
    const item = this.state.acItems[index];
    if (!item) return;
    const editor = document.getElementById("tts-editor");
    const pos = editor.selectionStart;
    const tok = item.example_token || `[${item.canonical}]`;
    const tagStr = `${tok} `;
    const enclosing = this.findEnclosingTagBounds(editor.value, pos);
    const replaceStart = enclosing ? enclosing.start : this.state.acStartPos;
    let replaceEnd = enclosing ? enclosing.end : pos;
    // Consume trailing single space when replacing an existing full tag so spaces don't double.
    if (enclosing && editor.value[replaceEnd] === " ") {
      replaceEnd += 1;
    }
    editor.focus();
    editor.setSelectionRange(replaceStart, replaceEnd);
    const ok = document.execCommand && document.execCommand("insertText", false, tagStr);
    if (!ok) {
      editor.value =
        editor.value.slice(0, replaceStart) + tagStr + editor.value.slice(replaceEnd);
      const newCaret = replaceStart + tagStr.length;
      editor.setSelectionRange(newCaret, newCaret);
    }
    this.saveEditorSelection();
    this.closeAutocomplete();
    this.syncEditorVisuals();
    this.schedulePreviewParse();
    this.scheduleSaveDraft();
  }

  saveEditorSelection() {
    const editor = document.getElementById("tts-editor");
    if (!editor) return;
    if (typeof editor.selectionStart === "number") {
      this.state.lastCaretStart = editor.selectionStart;
      this.state.lastCaretEnd = editor.selectionEnd ?? editor.selectionStart;
    }
  }

  insertTagAtCaret(tagText, { closePopover = false, showFeedback = false } = {}) {
    const editor = document.getElementById("tts-editor");
    const maxLen = editor.value.length;
    const isFocused = document.activeElement === editor;
    const rawStart = isFocused
      ? (editor.selectionStart ?? maxLen)
      : (this.state.lastCaretStart ?? maxLen);
    const rawEnd = isFocused
      ? (editor.selectionEnd ?? rawStart)
      : (this.state.lastCaretEnd ?? rawStart);
    let start = Math.max(0, Math.min(rawStart, maxLen));
    let end = Math.max(start, Math.min(rawEnd, maxLen));
    // Never insert a tag in the middle of an existing `[tag]` span (prevents orphan `urgent]`).
    if (start === end) {
      const enclosing = this.findEnclosingTagBounds(editor.value, start);
      if (enclosing) {
        start = enclosing.start;
        end = enclosing.end;
      }
    }
    const prevChar = start > 0 ? editor.value[start - 1] : "";
    const nextChar = end < maxLen ? editor.value[end] : "";
    const prefix = prevChar && !/\s/.test(prevChar) ? " " : "";
    const suffix = nextChar && /\s/.test(nextChar) ? "" : " ";
    const insert = `${prefix}${tagText}${suffix}`;

    editor.focus();
    editor.setSelectionRange(start, end);
    const ok = document.execCommand && document.execCommand("insertText", false, insert);
    const nextPos = start + insert.length;
    if (!ok) {
      editor.value = editor.value.slice(0, start) + insert + editor.value.slice(end);
    }
    editor.setSelectionRange(nextPos, nextPos);
    this.state.lastCaretStart = nextPos;
    this.state.lastCaretEnd = nextPos;
    this.syncEditorVisuals();
    this.schedulePreviewParse();
    this.scheduleSaveDraft();
    if (closePopover) {
      this.setAutotagPopoverOpen(false);
    }
    if (showFeedback) {
      showToast(`Etiqueta ${tagText} insertada`, "ok");
    }
  }

  // ── CORE ACTIONS ──────────────────────────────────────────────────────────

  async handlePolishScript() {
    const editor = document.getElementById("tts-editor");
    const text = editor.value;
    if (!text.trim()) {
      showToast("Escribí o pegá un texto antes de pulir la puntuación.", "error");
      return;
    }
    const btn = document.getElementById("btn-polish-script");
    if (btn) btn.disabled = true;
    try {
      const res = await apiJson("/api/polish-script", {
        method: "POST",
        body: JSON.stringify({ text }),
      });
      const count = (res.changes_applied || []).length;
      if (count === 0 && res.polished_text === text) {
        showToast("La puntuación ya está limpia y lista para locución.", "info");
        return;
      }
      editor.focus();
      editor.select();
      const inserted =
        document.execCommand && document.execCommand("insertText", false, res.polished_text);
      if (!inserted) {
        editor.value = res.polished_text;
      }
      this.saveEditorSelection();
      this.syncEditorVisuals();
      this.scheduleSaveDraft();
      await this.runPreviewParse();
      const summary =
        count > 0
          ? `Puntuación pulida (${count} ${count === 1 ? "mejora" : "mejoras"}) · Ctrl+Z para deshacer`
          : "Puntuación pulida · Ctrl+Z para deshacer";
      showToast(summary, "ok");
    } catch (err) {
      showToast(`Error puliendo puntuación: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async handleAutoTag() {
    const editor = document.getElementById("tts-editor");
    const text = editor.value.trim();
    if (!text) {
      showToast("Escribí o pegá un texto antes de etiquetar.", "error");
      return;
    }
    const niche = this.state.autoTagNiche;
    const polish = this.state.polishOnAutoTag;
    const currentProse = extractPlainProse(text);
    const sameProse = currentProse === this.state.lastAutoTagBaseProse;
    let passToUse = sameProse ? this.state.autoTagPassIndex : 0;

    const btn = document.getElementById("btn-auto-tag");
    btn.disabled = true;
    try {
      let res = await apiJson("/api/auto-tag", {
        method: "POST",
        body: JSON.stringify({ text, niche, polish, pass_variant: passToUse }),
      });

      // If the user clicked on an already-tagged script and Pass 0 matched verbatim,
      // automatically step into Pass 1 so the re-read always produces a crisp fresh pass!
      if (!sameProse && /\[[^\[\]]{1,64}\]/.test(text) && res.tagged_text.trim() === text) {
        passToUse = (passToUse + 1) % 3;
        res = await apiJson("/api/auto-tag", {
          method: "POST",
          body: JSON.stringify({ text, niche, polish, pass_variant: passToUse }),
        });
      }

      // Preserve browser Ctrl+Z undo stack!
      editor.focus();
      editor.select();
      const inserted =
        document.execCommand && document.execCommand("insertText", false, res.tagged_text);
      if (!inserted) {
        editor.value = res.tagged_text;
      }
      this.state.lastAutoTagBaseProse = extractPlainProse(res.tagged_text);
      this.state.autoTagPassIndex = ((res.pass_variant ?? passToUse) + 1) % 3;

      this.saveEditorSelection();
      this.syncEditorVisuals();
      this.scheduleSaveDraft();
      this.state.detectedNicheId = res.niche;
      this.state.activePhrases = res.phrases || [];
      document.getElementById("tts-niche-pill").hidden = false;
      document.getElementById("tts-niche-pill").textContent = res.niche_name;
      this.updateMasterLufsLabel();
      await this.runPreviewParse();

      const passLabel = res.pass_label || "Equilibrado";
      const tagWord = res.tags_inserted === 1 ? "etiqueta" : "etiquetas";
      showToast(
        `Guion releído y etiquetado (Pase ${passLabel} · ${res.tags_inserted} ${tagWord})`,
        "ok"
      );
    } catch (err) {
      showToast(`Error auto-etiquetando: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  }

  parseOptionalIntSeed(rawStr, label = "Semilla") {
    const trimmed = String(rawStr || "").trim();
    if (!trimmed) return { ok: true, value: null };
    if (!/^-?\d+$/.test(trimmed)) {
      return {
        ok: false,
        error: `${label} debe ser un número entero (ej. 42), sin decimales.`,
      };
    }
    const num = Number(trimmed);
    if (!Number.isSafeInteger(num)) {
      return { ok: false, error: `${label} fuera de rango entero válido.` };
    }
    return { ok: true, value: num };
  }

  async handleGenerateSpeech() {
    const editor = document.getElementById("tts-editor");
    const text = editor.value.trim();
    if (!text) {
      showToast("Escribí un guion para generar discurso.", "error");
      return;
    }

    const seedCheck = this.parseOptionalIntSeed(
      document.getElementById("inp-tts-seed").value,
      "Semilla"
    );
    if (!seedCheck.ok) {
      showToast(seedCheck.error, "error");
      return;
    }

    const btn = document.getElementById("btn-generate-speech");
    btn.disabled = true;
    document.getElementById("gen-btn-label").textContent = "Generando...";

    try {
      const isVox = this.state.engine === "voxcpm2";
      const payload = {
        text,
        engine: this.state.engine,
        voice_id: this.state.selectedVoiceId,
        niche: this.state.autoTagNiche,
        accent: "auto",
        speed: this.state.speed,
        keep_warm: this.state.keepWarm,
        force_regenerate: this.state.forceRegenerate,
        seed: seedCheck.value,
        master_enabled: this.state.masterEnabled,
      };
      if (isVox) {
        payload.guidance_scale = this.state.voxcpmCfg;
        payload.quality_mode = this.state.voxcpmQuality;
        payload.voxcpm_mode = this.state.voxcpmMode;
        payload.denoise = Boolean(this.state.voxcpmDenoise);
        payload.continuous_take = false;
        payload.reaction_sfx = false;
      } else {
        payload.temperature = this.state.temperature;
        payload.batch_size = this.state.batchSize;
        payload.continuous_take = this.state.continuousTake;
        payload.reaction_sfx = this.state.reactionSfx;
      }
      const res = await apiJson("/api/tts/generate", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      this.state.activeJobId = res.job_id;
      this.state.activeJob = res.job;
      this.renderDock();
      this.startJobPolling(res.job_id);
    } catch (err) {
      btn.disabled = false;
      document.getElementById("gen-btn-label").textContent = "Generar discurso";
      showToast(`Error iniciando generación: ${err.message}`, "error");
    }
  }

  applyVolume(vol) {
    const clamped = Math.max(0, Math.min(1, Number(vol) || 0));
    this.volumeLevel = clamped;
    if (clamped > 0) this.lastNonZeroVolume = clamped;
    this.mainAudio.volume = clamped;
    this.progressAudio.volume = clamped;
    this.previewAudio.volume = clamped;
    const sld = document.getElementById("sld-volume");
    if (sld) sld.value = String(Math.round(clamped * 100));
    const muteBtn = document.getElementById("btn-mute-toggle");
    if (muteBtn) muteBtn.classList.toggle("muted", clamped === 0);
    try {
      localStorage.setItem("vs_volume_v2", String(clamped));
    } catch (_) {}
  }

  updateLiveScrubBar() {
    const liveRow = document.getElementById("dock-live-scrub");
    if (!liveRow) return;
    if (!this.progressPreview.active) {
      liveRow.hidden = true;
      return;
    }
    const segs = this.progressPreview.readySegs || [];
    const doneDur = segs
      .filter((s) => Number(s.index) < this.progressPreview.nextIndex)
      .reduce((acc, s) => acc + (Number(s.duration_sec) || 0), 0);
    const totalReadyDur = segs.reduce((acc, s) => acc + (Number(s.duration_sec) || 0), 0);
    const avgDur = segs.length > 0 ? totalReadyDur / segs.length : 5;
    const estTotal = Math.max(
      totalReadyDur,
      avgDur * Math.max(this.progressPreview.totalPhrases || segs.length, 1)
    );
    const cur = doneDur + (Number(this.progressAudio.currentTime) || 0);
    const pct = estTotal > 0 ? Math.min(100, (cur / estTotal) * 100) : 0;
    liveRow.hidden = false;
    const fill = document.getElementById("dock-live-fill");
    if (fill) fill.style.width = `${pct.toFixed(1)}%`;
    const curEl = document.getElementById("dock-live-cur");
    if (curEl) curEl.textContent = formatClock(cur);
    const durEl = document.getElementById("dock-live-dur");
    if (durEl) durEl.textContent = `~${formatClock(estTotal)}`;
  }

  toggleExportPopover(forceOpen) {
    const pop = document.getElementById("export-menu-popover");
    const caret = document.getElementById("btn-dl-chevron");
    if (!pop || !caret) return;
    const open = typeof forceOpen === "boolean" ? forceOpen : pop.hidden;
    if (!open) {
      pop.hidden = true;
      caret.setAttribute("aria-expanded", "false");
      return;
    }
    const rect = caret.getBoundingClientRect();
    pop.hidden = false;
    const popRect = pop.getBoundingClientRect();
    const left = Math.max(12, Math.min(window.innerWidth - popRect.width - 12, rect.right - popRect.width));
    const top = Math.max(12, rect.top - popRect.height - 8);
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
    caret.setAttribute("aria-expanded", "true");
  }

  advanceProgressPreview() {
    if (!this.progressPreview.active) return;
    this.progressPreview.nextIndex += 1;
    const segs = this.progressPreview.readySegs || [];
    const nextSeg = segs.find((s) => Number(s.index) === this.progressPreview.nextIndex);
    if (nextSeg) {
      this.progressPreview.waiting = false;
      this.progressAudio.src = nextSeg.audio_url;
      this.progressAudio.play().catch(() => this.stopProgressPreview(true));
      return;
    }
    // If generation already completed and all segments finished, just stop quietly (already loaded paused).
    if (!this.state.activeJobId) {
      this.stopProgressPreview(true);
      return;
    }
    this.progressPreview.waiting = true;
  }

  stopProgressPreview(silent = false) {
    const wasActive = this.progressPreview.active;
    this.progressPreview.active = false;
    this.progressPreview.waiting = false;
    this.progressPreview.pendingCompletion = null;
    if (this.progressAudio.hasAttribute("src")) {
      try {
        this.progressAudio.pause();
        // Never call .load() after removing src: Chromium dispatches an error event that would loop.
        this.progressAudio.removeAttribute("src");
      } catch (_) {}
    }
    if (!silent && wasActive && this.state.activeJob) this.renderDock();
  }

  async handleCancelJob() {
    this.stopProgressPreview(true);
    const jobId = this.state.activeJobId;
    if (!jobId) return;
    const cancelBtn = document.getElementById("btn-cancel-job");
    if (cancelBtn) cancelBtn.disabled = true;
    try {
      const job = await apiJson(`/api/tts/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: "POST",
        body: "{}",
      });
      this.state.activeJob = job;
      this.renderDock();
      showToast("Cancelando generación...", "info");
    } catch (err) {
      showToast(`No se pudo cancelar: ${err.message}`, "error");
      if (cancelBtn) cancelBtn.disabled = false;
    }
  }

  startJobPolling(jobId) {
    clearInterval(this.pollTimer);
    this.pollInFlight = false;
    this.stopProgressPreview(true);
    this.progressPreview = {
      active: false,
      started: false,
      nextIndex: 1,
      waiting: false,
      jobStartMs: Date.now(),
      synthStartMs: 0,
      lastDoneNew: 0,
      lastSampleMs: 0,
      emaSecPerNew: null,
      estimatedEndMs: null,
      lastDisplayedSec: null,
      readySegs: [],
      totalPhrases: 0,
      pendingCompletion: null,
    };
    const cancelBtn = document.getElementById("btn-cancel-job");
    if (cancelBtn) cancelBtn.disabled = false;

    this.pollTimer = setInterval(async () => {
      if (this.pollInFlight) return;
      this.pollInFlight = true;
      try {
        const job = await apiJson(`/api/tts/jobs/${encodeURIComponent(jobId)}`);
        this.state.activeJob = job;
        this.renderDock();

        if (job.status === "completed") {
          clearInterval(this.pollTimer);
          this.state.activeJobId = null;
          const btn = document.getElementById("btn-generate-speech");
          btn.disabled = false;
          document.getElementById("gen-btn-label").textContent = "Generar discurso";

          if (job.speech) {
            const cacheStats = {
              speechId: job.speech.id,
              cacheHits: job.cache_hits || 0,
              synthesizedCount: job.synthesized_count || 0,
            };
            const segsMeta = job.report?.captions?.segments || null;
            this.state.lastCacheStats = cacheStats;
            if (this.progressPreview.active) {
              // Keep playing seamlessly to the final phrase — NEVER restart from 0:00!
              // Populate the final player bar paused so title/exports update cleanly right away.
              this.progressPreview.readySegs = Array.isArray(job.ready_segments)
                ? job.ready_segments
                : this.progressPreview.readySegs;
              this.loadSpeechIntoPlayer(job.speech, false, segsMeta);
              if (this.progressPreview.waiting) {
                const nextSeg = this.progressPreview.readySegs.find(
                  (s) => Number(s.index) === this.progressPreview.nextIndex
                );
                if (nextSeg) {
                  this.progressPreview.waiting = false;
                  this.progressAudio.src = nextSeg.audio_url;
                  this.progressAudio.play().catch(() => {
                    this.stopProgressPreview(true);
                  });
                } else {
                  this.stopProgressPreview(true);
                }
              }
            } else {
              // Short clip / cache hit finished before auto-preview started -> autoplay once;
              // if preview already played to completion -> load paused (no replay!).
              const shouldAutoplay = !this.progressPreview.started;
              this.loadSpeechIntoPlayer(job.speech, shouldAutoplay, segsMeta);
            }
            showToast(
              `Discurso listo (${Number(job.speech.duration_seconds).toFixed(1)}s · ${Number(job.speech.lufs).toFixed(1)} LUFS)`,
              "ok"
            );
          } else {
            this.stopProgressPreview(true);
            showToast("Discurso completado", "ok");
          }
          this.state.speeches = await apiJson("/api/speeches");
          this.renderHistoryTab();
          this.pollVramOnly();
        } else if (job.status === "cancelled") {
          this.stopProgressPreview(true);
          clearInterval(this.pollTimer);
          this.state.activeJobId = null;
          this.state.activeJob = null;
          document.getElementById("btn-generate-speech").disabled = false;
          document.getElementById("gen-btn-label").textContent = "Generar discurso";
          this.renderDock();
          this.pollVramOnly();
          showToast("Generación cancelada", "info");
        } else if (job.status === "failed") {
          this.stopProgressPreview(true);
          clearInterval(this.pollTimer);
          this.state.activeJobId = null;
          this.state.activeJob = null;
          document.getElementById("btn-generate-speech").disabled = false;
          document.getElementById("gen-btn-label").textContent = "Generar discurso";
          this.renderDock();
          this.pollVramOnly();
          showToast(`Error generando audio: ${job.error || "Fallo desconocido"}`, "error");
        }
      } catch (err) {
        clearInterval(this.pollTimer);
        this.state.activeJobId = null;
        document.getElementById("btn-generate-speech").disabled = false;
        document.getElementById("gen-btn-label").textContent = "Generar discurso";
        showToast(`Error sondeando estado: ${err.message}`, "error");
      } finally {
        this.pollInFlight = false;
      }
    }, 400);
  }

  stopPreviewAudio() {
    if (!this.previewAudio.paused) {
      this.previewAudio.pause();
    }
    if (this.state.playingPreviewUrl !== null) {
      this.state.playingPreviewUrl = null;
      this.renderSelectedVoice();
      this.renderVoicesView();
    }
  }

  stopMainAudioAndClearDock() {
    this.mainAudio.pause();
    this.mainAudio.removeAttribute("src");
    this.mainAudio.load();
    this.state.activeSpeech = null;
    this.state.activePhrases = [];
    this.state.activeCaptions = [];
    document.getElementById("dock-scrubber").value = 0;
    document.getElementById("dock-time-cur").textContent = "0:00";
    document.getElementById("dock-time-dur").textContent = "0:00";
    this.updatePlayIcon();
    this.renderDock();
  }

  async fetchCaptionsForActiveSpeech(speech) {
    if (!speech?.captions_path) return;
    try {
      const doc = await apiJson(
        `/api/audio/${speech.captions_path}?v=${Date.now()}`
      );
      if (this.state.activeSpeech?.id === speech.id && Array.isArray(doc?.segments)) {
        this.state.activeCaptions = doc.segments;
        this.renderActingBreakdown();
      }
    } catch (_) {}
  }

  loadSpeechIntoPlayer(speech, autoPlay = false, captionSegments = null) {
    this.stopPreviewAudio();
    this.state.activeSpeech = speech;
    try {
      this.state.activePhrases = JSON.parse(speech.phrases_json || "[]");
    } catch (_) {
      this.state.activePhrases = [];
    }
    this.state.activeCaptions = Array.isArray(captionSegments) ? captionSegments : [];
    // Reset scrubber & clocks cleanly before loading new audio
    document.getElementById("dock-scrubber").value = 0;
    document.getElementById("dock-time-cur").textContent = "0:00";
    document.getElementById("dock-time-dur").textContent = formatClock(speech.duration_seconds);

    const url = `/api/audio/${speech.audio_path}?v=${Date.now()}`;
    this.mainAudio.src = url;
    this.renderDock();
    this.renderHistoryTab();
    if (!Array.isArray(captionSegments)) {
      this.fetchCaptionsForActiveSpeech(speech);
    }
    if (autoPlay) {
      this.mainAudio.play().catch(() => {});
    }
  }

  seekAndPlayMainAudio(targetSec) {
    if (!this.state.activeSpeech || !Number.isFinite(targetSec)) return;
    this.stopPreviewAudio();
    const clamped = Math.max(0, targetSec);
    if (this.mainAudio.readyState >= 1) {
      this.mainAudio.currentTime = clamped;
      this.mainAudio.play().catch(() => {});
      this.highlightPlayingBreakdownRow(clamped);
    } else {
      const onLoaded = () => {
        this.mainAudio.removeEventListener("loadedmetadata", onLoaded);
        this.mainAudio.currentTime = clamped;
        this.mainAudio.play().catch(() => {});
        this.highlightPlayingBreakdownRow(clamped);
      };
      this.mainAudio.addEventListener("loadedmetadata", onLoaded);
    }
  }

  async handleRerollPhrase(phraseIndex) {
    const sp = this.state.activeSpeech;
    if (!sp || this.state.rerollingPhraseIndex !== null) return;
    this.state.rerollingPhraseIndex = phraseIndex;
    this.renderActingBreakdown();

    try {
      const res = await apiJson(
        `/api/speeches/${encodeURIComponent(sp.id)}/phrases/${encodeURIComponent(phraseIndex)}/reroll`,
        {
          method: "POST",
          body: JSON.stringify({}),
        }
      );

      this.state.activeSpeech = res.speech;
      try {
        this.state.activePhrases = JSON.parse(res.speech.phrases_json || "[]");
      } catch (_) {}
      this.state.activeCaptions = Array.isArray(res.report?.captions?.segments)
        ? res.report.captions.segments
        : [];
      this.state.rerollingPhraseIndex = null;

      // Reload audio with cache buster and seek directly to the re-rolled phrase!
      const updatedSeg =
        this.state.activeCaptions.find((s) => Number(s.id) === Number(phraseIndex)) ||
        this.state.activeCaptions[phraseIndex - 1];
      const seekSec = updatedSeg ? Number(updatedSeg.start) : 0;

      this.stopPreviewAudio();
      this.mainAudio.pause();
      const onMeta = () => {
        this.mainAudio.removeEventListener("loadedmetadata", onMeta);
        this.mainAudio.currentTime = Math.max(0, seekSec);
        this.mainAudio.play().catch(() => {});
        this.highlightPlayingBreakdownRow(seekSec);
      };
      this.mainAudio.addEventListener("loadedmetadata", onMeta);
      this.mainAudio.src = `${res.audio_url}?v=${Date.now()}`;
      this.mainAudio.load();

      this.renderDock();
      this.state.speeches = await apiJson("/api/speeches");
      this.renderHistoryTab();
      this.pollVramOnly();
      showToast(`Frase #${phraseIndex} re-tomada y masterizada`, "ok");
    } catch (err) {
      this.state.rerollingPhraseIndex = null;
      this.renderActingBreakdown();
      showToast(`Error re-tomando frase #${phraseIndex}: ${err.message}`, "error");
    }
  }

  // ── BROWSER MICROPHONE RECORDING (MediaRecorder -> WebM/OGG) ──────────────

  cleanupMicStream() {
    clearInterval(this.micTimerInterval);
    this.micTimerInterval = null;
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) {
        try {
          track.stop();
        } catch (_) {}
      }
      this.micStream = null;
    }
    this.mediaRecorder = null;
    this.micChunks = [];
    this.state.micRecordingTarget = null;
    this.state.micElapsedSec = 0;
    this.updateUploadMicUi();
    if (this.state.packModalVoiceId && !document.getElementById("modal-voice-pack").hidden) {
      this.renderVoicePackModal();
    }
  }

  stopMicRecording({ cancel = false } = {}) {
    this.micCancelOnStop = cancel;
    if (this.mediaRecorder && this.mediaRecorder.state !== "inactive") {
      try {
        this.mediaRecorder.stop();
      } catch (_) {
        this.cleanupMicStream();
      }
    } else {
      this.cleanupMicStream();
    }
  }

  updateUploadMicUi() {
    const btn = document.getElementById("btn-upload-mic-record");
    const lbl = document.getElementById("upload-mic-btn-label");
    const timer = document.getElementById("upload-mic-timer");
    if (!btn || !lbl || !timer) return;
    const isUploadRec = this.state.micRecordingTarget?.mode === "upload";
    btn.classList.toggle("recording", isUploadRec);
    lbl.textContent = isUploadRec ? "■ Detener" : "🎙 Grabar micrófono";
    timer.hidden = !isUploadRec;
    timer.textContent = formatRecClock(this.state.micElapsedSec);
  }

  async toggleMicRecording(target) {
    const cur = this.state.micRecordingTarget;
    if (cur) {
      const sameTarget =
        cur.mode === target.mode &&
        cur.kind === target.kind &&
        cur.voiceId === target.voiceId &&
        cur.key === target.key;
      this.stopMicRecording({ cancel: !sameTarget });
      if (sameTarget) return;
    }

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      showToast("Tu navegador no soporta grabación de micrófono en este contexto.", "error");
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      showToast("MediaRecorder no está disponible en este navegador.", "error");
      return;
    }

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      const msg =
        err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError"
          ? "Permiso de micrófono denegado. Habilitalo en la barra del navegador e intentá de nuevo."
          : err?.name === "NotFoundError"
            ? "No se detectó ningún micrófono conectado."
            : `No se pudo abrir el micrófono: ${err?.message || err}`;
      showToast(msg, "error");
      return;
    }

    const mime = pickSupportedAudioMime();
    let recorder;
    try {
      recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
    } catch (err) {
      for (const t of stream.getTracks()) t.stop();
      showToast(`No se pudo iniciar la grabación: ${err?.message || err}`, "error");
      return;
    }

    this.micStream = stream;
    this.mediaRecorder = recorder;
    this.micChunks = [];
    this.micCancelOnStop = false;
    this.state.micRecordingTarget = target;
    this.state.micElapsedSec = 0;

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        this.micChunks.push(ev.data);
      }
    };

    recorder.onstop = async () => {
      const wasCancelled = this.micCancelOnStop;
      const recTarget = this.state.micRecordingTarget;
      const chunks = this.micChunks.slice();
      const effectiveMime = recorder.mimeType || mime || "audio/webm";
      this.cleanupMicStream();

      if (wasCancelled || !recTarget || !chunks.length) {
        return;
      }

      const blob = new Blob(chunks, { type: effectiveMime });
      if (blob.size < 128) {
        showToast("La grabación fue demasiado corta.", "error");
        return;
      }
      const ext = extFromAudioMime(effectiveMime);
      const filename =
        recTarget.mode === "pack"
          ? `mic_${recTarget.kind}_${recTarget.key}.${ext}`
          : `grabacion_mic.${ext}`;
      const recordedFile = new File([blob], filename, { type: effectiveMime });

      if (recTarget.mode === "upload") {
        this.setPendingUploadFile(recordedFile);
        const audioEl = document.getElementById("upload-mic-preview");
        if (audioEl) {
          if (this.state.uploadMicPreviewUrl) {
            URL.revokeObjectURL(this.state.uploadMicPreviewUrl);
          }
          const url = URL.createObjectURL(blob);
          this.state.uploadMicPreviewUrl = url;
          audioEl.src = url;
          audioEl.hidden = false;
        }
        showToast("Grabación lista — escuchala y guardá la voz.", "ok");
      } else if (recTarget.mode === "pack") {
        await this.uploadVoicePackFile(recTarget, recordedFile);
      }
    };

    recorder.start(200);
    this.updateUploadMicUi();
    if (target.mode === "pack") {
      this.renderVoicePackModal();
    }
    this.micTimerInterval = setInterval(() => {
      this.state.micElapsedSec += 1;
      this.updateUploadMicUi();
      if (this.state.micRecordingTarget?.mode === "pack") {
        const timerEl = document.querySelector("#voice-pack-body .btn-pack-mic.recording .rec-timer");
        if (timerEl) {
          timerEl.textContent = formatRecClock(this.state.micElapsedSec);
        }
      }
    }, 1000);
  }

  async uploadVoicePackFile(target, file) {
    if (!file || !target) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      showToast("El archivo supera el límite de 1.5 GB.", "error");
      return;
    }
    this.state.packBusySlot = `${target.kind}:${target.key}`;
    this.renderVoicePackModal();
    try {
      const params = new URLSearchParams({ filename: file.name || "media.mp4" });
      if (target.kind === "style") {
        const res = await apiStreamFile(
          `/api/voices/${encodeURIComponent(target.voiceId)}/styles/${encodeURIComponent(target.key)}/upload-file?${params.toString()}`,
          file
        );
        const iclNote = res.auto_transcribed ? " · Whisper transcribió ICL" : "";
        showToast(`Estilo "${target.key}" guardado (${res.duration_sec}s${iclNote})`, "ok");
      } else {
        const res = await apiStreamFile(
          `/api/voices/${encodeURIComponent(target.voiceId)}/reactions/${encodeURIComponent(target.key)}/upload-file?${params.toString()}`,
          file
        );
        showToast(`Reacción "${target.key}" guardada (${res.duration_sec}s)`, "ok");
      }
      this.state.voices = await apiJson("/api/voices");
      this.renderSelectedVoice();
      this.renderVoicesView();
      this.renderVoicePackModal();
    } catch (err) {
      showToast(`Error subiendo clip: ${err.message}`, "error");
    } finally {
      this.state.packBusySlot = null;
      this.state.packUploadTarget = null;
      this.renderVoicePackModal();
    }
  }

  updatePlayIcon() {
    const icon = document.getElementById("icon-dock-play");
    if (!icon) return;
    if (this.mainAudio.paused) {
      icon.innerHTML = `<path d="M5.5 3.6l9.4 5.4-9.4 5.4V3.6z"/>`;
    } else {
      icon.innerHTML = `<rect x="4.5" y="3.5" width="3.4" height="11" rx="1"/><rect x="10.1" y="3.5" width="3.4" height="11" rx="1"/>`;
    }
  }

  togglePreviewAudio(url) {
    if (!url) return;
    if (this.state.playingPreviewUrl === url && !this.previewAudio.paused) {
      this.stopPreviewAudio();
      return;
    }
    // Prevent audio overlap: pause main player when previewing a voice
    if (!this.mainAudio.paused) {
      this.mainAudio.pause();
    }
    this.previewAudio.src = url;
    this.state.playingPreviewUrl = url;
    this.previewAudio.play().catch((err) => showToast(`Audio error: ${err.message}`, "error"));
    this.previewAudio.onended = () => {
      this.state.playingPreviewUrl = null;
      this.renderSelectedVoice();
      this.renderVoicesView();
    };
    this.renderSelectedVoice();
    this.renderVoicesView();
  }

  async handleEvictVram() {
    this.state.busyEvicting = true;
    this.renderVramRail();
    try {
      const res = await apiJson("/api/vram/evict", { method: "POST", body: "{}" });
      if (this.state.doctor) this.state.doctor.vram = res.vram;
      showToast("VRAM liberada correctamente", "ok");
    } catch (err) {
      showToast(`Error liberando VRAM: ${err.message}`, "error");
    } finally {
      this.state.busyEvicting = false;
      this.renderVramRail();
      this.renderModelStatus();
      if (this.state.activeView === "doctor") this.renderDoctorView();
    }
  }

  switchView(view) {
    this.state.activeView = view;
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === view);
    });
    document.querySelectorAll(".view-pane").forEach((pane) => {
      pane.hidden = pane.id !== `view-${view}`;
    });
    if (view === "doctor") {
      this.pollVramOnly();
    }
  }

  closeAllModals() {
    if (this.state.micRecordingTarget) {
      this.stopMicRecording({ cancel: true });
    }
    document.querySelectorAll(".modal-backdrop").forEach((m) => {
      m.hidden = true;
    });
  }

  setPendingUploadFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      this.state.pendingUploadFile = null;
      document.getElementById("inp-up-file").value = "";
      showToast(
        `El archivo pesa ${(file.size / (1024 * 1024)).toFixed(1)} MB y supera el límite de 1.5 GB.`,
        "error"
      );
      return;
    }
    this.state.pendingUploadFile = file;
    const sizeLabel =
      file.size >= 1024 * 1024
        ? `${(file.size / (1024 * 1024)).toFixed(1)} MB`
        : `${(file.size / 1024).toFixed(0)} KB`;
    document.getElementById("dropzone-label").innerHTML =
      `<strong>${escapeHtml(file.name)}</strong> (${sizeLabel})<br/><span>Listo: se extrae y normaliza el audio automáticamente.</span>`;
  }

  openEditVoiceModal(voiceId) {
    const v = this.state.voices.find((x) => x.id === voiceId);
    if (!v) return;
    document.getElementById("inp-edit-voice-id").value = v.id;
    document.getElementById("inp-edit-name").value = v.name || "";
    const langSel = document.getElementById("inp-edit-lang");
    if (![...langSel.options].some((o) => o.value === v.language)) {
      const opt = document.createElement("option");
      opt.value = v.language;
      opt.textContent = v.language;
      langSel.appendChild(opt);
    }
    langSel.value = v.language || "es";
    document.getElementById("inp-edit-instruct").value = v.instruct || "";
    document.getElementById("inp-edit-desc").value = v.description || "";
    document.getElementById("inp-edit-reftext").value = v.ref_text || "";
    document.getElementById("modal-edit-voice").hidden = false;
  }

  // ── EVENT BINDING ─────────────────────────────────────────────────────────

  bindEvents() {
    // Left rail navigation
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => this.switchView(btn.dataset.view));
    });

    // Right inspector tabs (Configuración | Historial)
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.inspectorTab;
        this.state.inspectorTab = tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.getElementById("tab-settings").hidden = tab !== "settings";
        document.getElementById("tab-history").hidden = tab !== "history";
      });
    });

    // Global keyboard shortcuts (Escape, Ctrl/Cmd+Enter, Ctrl/Cmd+Shift+P, Space play/pause)
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        this.closeAllModals();
        this.closeAutocomplete();
        this.setAutotagPopoverOpen(false);
        document.getElementById("voice-quick-menu").hidden = true;
        return;
      }

      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key === "Enter" && this.state.activeView === "tts") {
        const modalOpen = [...document.querySelectorAll(".modal-backdrop")].some((m) => !m.hidden);
        if (!modalOpen && !this.state.activeJobId) {
          e.preventDefault();
          this.handleGenerateSpeech();
        }
        return;
      }

      if (mod && e.shiftKey && (e.key === "P" || e.key === "p") && this.state.activeView === "tts") {
        const modalOpen = [...document.querySelectorAll(".modal-backdrop")].some((m) => !m.hidden);
        if (!modalOpen) {
          e.preventDefault();
          this.handlePolishScript();
        }
        return;
      }

      if (e.code === "Space" || e.key === " ") {
        const activeEl = document.activeElement;
        const tag = activeEl?.tagName || "";
        const isEditable =
          tag === "TEXTAREA" ||
          tag === "INPUT" ||
          tag === "SELECT" ||
          tag === "BUTTON" ||
          tag === "A" ||
          Boolean(activeEl?.isContentEditable);
        const modalOpen = [...document.querySelectorAll(".modal-backdrop")].some((m) => !m.hidden);
        if (!isEditable && !modalOpen && this.state.activeSpeech) {
          e.preventDefault();
          if (this.mainAudio.paused) {
            this.stopPreviewAudio();
            this.mainAudio.play().catch(() => {});
          } else {
            this.mainAudio.pause();
          }
        }
      }
    });

    // Click backdrop closes modal (and cleanly stops any active mic stream)
    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (e) => {
        if (e.target === backdrop) {
          if (this.state.micRecordingTarget) {
            this.stopMicRecording({ cancel: true });
          }
          backdrop.hidden = true;
        }
      });
    });

    // History search filter
    const histSearch = document.getElementById("inp-history-search");
    if (histSearch) {
      histSearch.addEventListener("input", (e) => {
        this.state.historySearchQuery = e.target.value;
        this.renderHistoryTab();
      });
    }

    // Upload voice modal mic recorder toggle
    const uploadMicBtn = document.getElementById("btn-upload-mic-record");
    if (uploadMicBtn) {
      uploadMicBtn.addEventListener("click", () => {
        this.toggleMicRecording({ mode: "upload" });
      });
    }

    // Editor input, caret tracking & keyboard autocomplete
    const editor = document.getElementById("tts-editor");
    editor.addEventListener("input", () => {
      if (extractPlainProse(editor.value) !== this.state.lastAutoTagBaseProse) {
        this.state.autoTagPassIndex = 0;
      }
      this.saveEditorSelection();
      this.syncEditorVisuals();
      this.updateTagAutocomplete();
      this.schedulePreviewParse();
      this.scheduleSaveDraft();
    });
    editor.addEventListener("mousedown", () => this.saveEditorSelection());
    editor.addEventListener("mouseup", () => this.saveEditorSelection());
    editor.addEventListener("click", () => {
      this.saveEditorSelection();
      this.updateTagAutocomplete();
    });
    editor.addEventListener("keyup", () => this.saveEditorSelection());
    editor.addEventListener("select", () => this.saveEditorSelection());
    editor.addEventListener("blur", () => this.saveEditorSelection());

    // Keep portal popovers cleanly anchored on resize & scroll
    window.addEventListener("resize", () => {
      this.positionAutotagPopover();
      if (this.state.acOpen) {
        this.positionAutocompleteAtCaret(this.state.acStartPos);
      }
    });
    const editorScroll = document.getElementById("editor-scroll");
    if (editorScroll) {
      editorScroll.addEventListener("scroll", () => {
        if (this.state.acOpen) {
          this.positionAutocompleteAtCaret(this.state.acStartPos);
        }
      });
    }

    // Prevent tag chips & autocomplete items from stealing editor focus before reading caret!
    document.getElementById("autotag-popover").addEventListener("mousedown", (e) => {
      if (e.target.closest("[data-insert-tag]")) {
        e.preventDefault();
      }
    });
    document.getElementById("tag-autocomplete").addEventListener("mousedown", (e) => {
      if (e.target.closest("[data-ac-idx]")) {
        e.preventDefault();
      }
    });
    editor.addEventListener("keydown", (e) => {
      if (!this.state.acOpen) return;
      if (e.key === "ArrowDown") {
        e.preventDefault();
        this.state.acIndex = (this.state.acIndex + 1) % this.state.acItems.length;
        this.updateAutocompleteHighlight();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        this.state.acIndex =
          (this.state.acIndex - 1 + this.state.acItems.length) % this.state.acItems.length;
        this.updateAutocompleteHighlight();
      } else if (e.key === "Enter" || e.key === "Tab") {
        e.preventDefault();
        this.applyAutocomplete(this.state.acIndex);
      } else if (e.key === "Escape") {
        this.closeAutocomplete();
      }
    });

    // Clear editor (undoable via Ctrl+Z), Sample loader & polish button
    const clearBtn = document.getElementById("btn-clear-editor");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        if (!editor.value) return;
        editor.focus();
        editor.select();
        const ok = document.execCommand && document.execCommand("insertText", false, "");
        if (!ok) editor.value = "";
        this.state.autoTagPassIndex = 0;
        this.state.lastAutoTagBaseProse = null;
        this.saveEditorSelection();
        this.syncEditorVisuals();
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
        showToast("Texto borrado · Ctrl+Z para deshacer", "info");
      });
    }

    document.getElementById("btn-load-sample").addEventListener("click", () => {
      editor.focus();
      editor.select();
      const ok = document.execCommand && document.execCommand("insertText", false, SAMPLE_PRO_SHOWCASE);
      if (!ok) editor.value = SAMPLE_PRO_SHOWCASE;
      this.state.autoTagPassIndex = 0;
      this.state.lastAutoTagBaseProse = null;
      this.saveEditorSelection();
      this.syncEditorVisuals();
      this.schedulePreviewParse();
      this.scheduleSaveDraft();
      showToast("Ejemplo cargado: La cabina vacía (119 palabras · multi-emoción)", "info");
    });

    document.getElementById("btn-polish-script").addEventListener("click", () => {
      this.handlePolishScript();
    });

    // Dual-engine switcher + VoxCPM2 controls
    document.querySelectorAll("[data-engine]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = btn.dataset.engine === "voxcpm2" ? "voxcpm2" : "qwen3_tts";
        if (this.state.engine === next) return;
        this.state.engine = next;
        this.updateControlVisuals();
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
      });
    });
    document.querySelectorAll("[data-voxcpm-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.state.voxcpmMode = btn.dataset.voxcpmMode === "ultimate" ? "ultimate" : "controllable";
        this.updateControlVisuals();
        this.scheduleSaveDraft();
      });
    });
    const sldVoxCfg = document.getElementById("sld-voxcpm-cfg");
    if (sldVoxCfg) {
      sldVoxCfg.addEventListener("input", (e) => {
        this.state.voxcpmCfg = Number(e.target.value);
        this.updateControlVisuals();
        this.scheduleSaveDraft();
      });
    }
    document.querySelectorAll("[data-voxcpm-quality]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.dataset.voxcpmQuality;
        this.state.voxcpmQuality = ["fast", "studio", "ultra"].includes(q) ? q : "studio";
        this.updateControlVisuals();
        this.scheduleSaveDraft();
      });
    });
    const chkDenoise = document.getElementById("chk-voxcpm-denoise");
    if (chkDenoise) {
      chkDenoise.addEventListener("change", (e) => {
        this.state.voxcpmDenoise = e.target.checked;
        this.scheduleSaveDraft();
      });
    }

    // Qwen3-TTS controls: Continuous Take, Reaction SFX, Temperature & GPU Batch size
    const chkCont = document.getElementById("chk-continuous-take");
    if (chkCont) {
      chkCont.addEventListener("change", (e) => {
        this.state.continuousTake = e.target.checked;
        this.updateControlVisuals();
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
      });
    }
    const chkReact = document.getElementById("chk-reaction-sfx");
    if (chkReact) {
      chkReact.addEventListener("change", (e) => {
        this.state.reactionSfx = e.target.checked;
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
      });
    }
    document.getElementById("sld-temp").addEventListener("input", (e) => {
      this.state.temperature = Number(e.target.value);
      this.updateControlVisuals();
      this.scheduleSaveDraft();
    });
    document.querySelectorAll("[data-batch-size]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.state.batchSize = Number(btn.dataset.batchSize) || 3;
        this.updateControlVisuals();
        this.scheduleSaveDraft();
      });
    });

    // Common Speed slider
    document.getElementById("sld-speed").addEventListener("input", (e) => {
      this.state.speed = Number(e.target.value);
      this.updateControlVisuals();
      this.scheduleSaveDraft();
    });
    document.getElementById("chk-master-enabled").addEventListener("change", (e) => {
      this.state.masterEnabled = e.target.checked;
      this.scheduleSaveDraft();
    });
    document.getElementById("chk-keep-warm").addEventListener("change", (e) => {
      this.state.keepWarm = e.target.checked;
      this.scheduleSaveDraft();
    });
    document.getElementById("chk-force-regenerate").addEventListener("change", (e) => {
      this.state.forceRegenerate = e.target.checked;
    });
    document.getElementById("inp-tts-seed").addEventListener("input", (e) => {
      this.state.seed = e.target.value;
      this.scheduleSaveDraft();
    });
    document.getElementById("btn-reset-settings").addEventListener("click", () => {
      if (this.state.engine === "voxcpm2") {
        this.state.voxcpmMode = "controllable";
        this.state.voxcpmCfg = 2.0;
        this.state.voxcpmQuality = "studio";
        this.state.voxcpmDenoise = false;
      } else {
        this.state.continuousTake = true;
        this.state.reactionSfx = false;
        this.state.temperature = this.state.selectedVoiceId === "narrador_curiosidades_mx" ? 0.72 : 0.62;
        this.state.batchSize = 3;
      }
      this.state.speed = 1.00;
      this.state.keepWarm = true;
      this.state.forceRegenerate = false;
      this.state.masterEnabled = true;
      this.state.seed = "";
      this.updateControlVisuals();
      this.schedulePreviewParse();
      this.scheduleSaveDraft();
      showToast("Valores restablecidos", "info");
    });

    // Auto-tag, upward tag-palette popover, Generate & Cancel
    document.getElementById("btn-auto-tag").addEventListener("click", () => this.handleAutoTag());
    document.getElementById("btn-autotag-chevron").addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = document.getElementById("autotag-popover");
      this.setAutotagPopoverOpen(pop.hidden);
    });
    document.getElementById("chk-polish-on-autotag").addEventListener("change", (e) => {
      this.state.polishOnAutoTag = e.target.checked;
    });
    document.getElementById("inp-tag-search").addEventListener("input", (e) => {
      this.state.tagSearchQuery = e.target.value;
      this.renderTagPalettePopover();
    });
    document.getElementById("btn-generate-speech").addEventListener("click", () => {
      this.handleGenerateSpeech();
    });
    document.getElementById("btn-cancel-job").addEventListener("click", () => {
      this.handleCancelJob();
    });

    const volSlider = document.getElementById("sld-volume");
    if (volSlider) {
      volSlider.value = String(Math.round(this.volumeLevel * 100));
      volSlider.addEventListener("input", () => {
        this.applyVolume(Number(volSlider.value) / 100);
      });
    }
    const muteBtn = document.getElementById("btn-mute-toggle");
    if (muteBtn) {
      muteBtn.addEventListener("click", () => {
        this.applyVolume(this.volumeLevel > 0 ? 0 : this.lastNonZeroVolume || 0.6);
      });
    }

    const dlCaret = document.getElementById("btn-dl-chevron");
    const dlPop = document.getElementById("export-menu-popover");
    if (dlCaret && dlPop) {
      dlCaret.addEventListener("click", (e) => {
        e.stopPropagation();
        this.toggleExportPopover();
      });
      dlPop.addEventListener("click", () => {
        this.toggleExportPopover(false);
      });
      document.addEventListener("click", (e) => {
        if (!dlPop.hidden && !dlPop.contains(e.target) && !dlCaret.contains(e.target)) {
          this.toggleExportPopover(false);
        }
      });
    }

    // Voice pill dropdown, inspector voice preview & picker modal
    document.getElementById("btn-voice-pill").addEventListener("click", (e) => {
      e.stopPropagation();
      const menu = document.getElementById("voice-quick-menu");
      menu.hidden = !menu.hidden;
    });
    document.getElementById("btn-inspector-voice-card").addEventListener("click", () => {
      this.renderVoicesView();
      document.getElementById("modal-voice-picker").hidden = false;
    });
    document.getElementById("btn-insp-voice-preview").addEventListener("click", (e) => {
      this.togglePreviewAudio(e.currentTarget.dataset.url);
    });

    // Open Upload voice modal
    const openUpload = () => {
      this.state.pendingUploadFile = null;
      const previewEl = document.getElementById("upload-mic-preview");
      if (previewEl) {
        previewEl.pause();
        previewEl.removeAttribute("src");
        previewEl.hidden = true;
      }
      document.getElementById("modal-upload-voice").hidden = false;
    };
    document.getElementById("btn-open-upload-voice").addEventListener("click", openUpload);
    document.getElementById("btn-voices-add-top").addEventListener("click", openUpload);

    // Open Design AI Voice modal (VoxCPM2 /api/voices/design)
    const openDesign = () => {
      document.getElementById("modal-design-voice").hidden = false;
    };
    const btnOpenDesign = document.getElementById("btn-open-design-voice");
    if (btnOpenDesign) btnOpenDesign.addEventListener("click", openDesign);
    const btnVoicesDesign = document.getElementById("btn-voices-design-top");
    if (btnVoicesDesign) btnVoicesDesign.addEventListener("click", openDesign);
    document.querySelectorAll("[data-design-preset]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const desc = document.getElementById("inp-des-desc");
        if (desc) desc.value = chip.dataset.designPreset || "";
      });
    });
    const formDesign = document.getElementById("form-design-voice");
    if (formDesign) {
      formDesign.addEventListener("submit", async (e) => {
        e.preventDefault();
        const name = document.getElementById("inp-des-name").value.trim();
        const accent = document.getElementById("inp-des-accent").value;
        const gender = document.getElementById("inp-des-gender").value;
        const description = document.getElementById("inp-des-desc").value.trim();
        const sampleText = document.getElementById("inp-des-sample").value.trim() || null;
        if (!name || !description) {
          showToast("Ingresá nombre y descripción para diseñar la voz.", "error");
          return;
        }
        const btn = document.getElementById("btn-submit-design-voice");
        btn.disabled = true;
        btn.textContent = "Diseñando con VoxCPM2...";
        try {
          const res = await apiJson("/api/voices/design", {
            method: "POST",
            body: JSON.stringify({
              name,
              accent,
              gender,
              description,
              sample_text: sampleText,
              keep_warm: this.state.keepWarm,
            }),
          });
          document.getElementById("modal-design-voice").hidden = true;
          formDesign.reset();
          this.state.voices = await apiJson("/api/voices");
          this.state.selectedVoiceId = res.voice.id;
          this.renderSelectedVoice();
          this.renderVoicesView();
          showToast(`Voz "${res.voice.name}" creada con VoxCPM2 (${res.duration_sec}s)`, "ok");
        } catch (err) {
          showToast(`Error diseñando voz: ${err.message}`, "error");
        } finally {
          btn.disabled = false;
          btn.textContent = "Crear voz con VoxCPM2";
        }
      });
    }

    // Drag-and-drop highlight + file size validation on upload dropzone
    const dropzone = document.getElementById("dropzone-voice");
    const fileInput = document.getElementById("inp-up-file");
    fileInput.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) this.setPendingUploadFile(f);
    });
    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });
    ["dragleave", "dragend", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) this.setPendingUploadFile(f);
    });

    // Submit Upload Voice
    document.getElementById("form-upload-voice").addEventListener("submit", async (e) => {
      e.preventDefault();
      const file = this.state.pendingUploadFile || fileInput.files?.[0];
      const name = document.getElementById("inp-up-name").value.trim();
      const language = document.getElementById("inp-up-lang").value;
      const instruct = document.getElementById("inp-up-instruct").value.trim() || null;
      const refText = document.getElementById("inp-up-reftext").value.trim() || null;
      const trainLora = Boolean(document.getElementById("chk-up-train-lora")?.checked);

      if (!name) {
        showToast("Ingresá un nombre para la voz.", "error");
        return;
      }
      if (!file) {
        showToast("Elegí un archivo de audio o video (MP4, MOV, MP3, WAV...).", "error");
        return;
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        showToast("El archivo supera el límite de 1.5 GB.", "error");
        return;
      }

      const btn = document.getElementById("btn-submit-upload");
      btn.disabled = true;
      btn.textContent = "Extrayendo y normalizando audio...";
      try {
        const params = new URLSearchParams({
          name,
          filename: file.name || "media.mp4",
          language,
          train_lora: trainLora ? "true" : "false",
        });
        if (instruct) params.set("instruct", instruct);
        if (refText) params.set("ref_text", refText);
        const res = await apiStreamFile(`/api/voices/upload-file?${params.toString()}`, file);
        document.getElementById("modal-upload-voice").hidden = true;
        document.getElementById("form-upload-voice").reset();
        this.state.pendingUploadFile = null;
        const previewEl = document.getElementById("upload-mic-preview");
        if (previewEl) {
          previewEl.pause();
          previewEl.removeAttribute("src");
          previewEl.hidden = true;
        }
        document.getElementById("dropzone-label").innerHTML =
          `<strong>Elegí un audio o video (MP4, MOV, MP3, WAV...)</strong> o arrastralo acá.<br/><span>Extrae y normaliza el audio automáticamente a 48 kHz mono (sin convertir aparte).</span>`;

        this.state.voices = await apiJson("/api/voices");
        this.state.selectedVoiceId = res.voice.id;
        this.renderSelectedVoice();
        this.renderVoicesView();
        const iclNote = res.auto_transcribed
          ? " · Whisper transcribió la referencia (ICL activo)"
          : "";
        showToast(`Voz "${res.voice.name}" clonada (${res.duration_sec}s listos${iclNote})`, "ok");
        if (res.lora_job) {
          this.startLoraPolling(res.lora_job);
          showToast("Entrenamiento LoRA iniciado (~2–4 min en GPU)", "info");
        } else if (res.lora_error) {
          showToast(`Voz creada, pero no inició LoRA: ${res.lora_error}`, "error");
        }
      } catch (err) {
        showToast(`Error subiendo voz: ${err.message}`, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Guardar y normalizar voz";
      }
    });

    // Hidden file input for Voice Pack styles & reactions uploads
    const packFileInput = document.getElementById("inp-pack-file");
    packFileInput.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      const target = this.state.packUploadTarget;
      packFileInput.value = "";
      await this.uploadVoicePackFile(target, file);
    });

    const loraFileInput = document.getElementById("inp-lora-file");
    if (loraFileInput) {
      loraFileInput.addEventListener("change", async (e) => {
        const file = e.target.files?.[0];
        const voiceId = this.state.loraUploadVoiceId;
        loraFileInput.value = "";
        await this.uploadVoiceLoraFile(voiceId, file);
      });
    }

    // Submit Edit Voice (PATCH /api/voices/{id})
    document.getElementById("form-edit-voice").addEventListener("submit", async (e) => {
      e.preventDefault();
      const id = document.getElementById("inp-edit-voice-id").value;
      const name = document.getElementById("inp-edit-name").value.trim();
      if (!id || !name) return;
      const btn = document.getElementById("btn-submit-edit-voice");
      btn.disabled = true;
      try {
        await apiJson(`/api/voices/${encodeURIComponent(id)}`, {
          method: "PATCH",
          body: JSON.stringify({
            name,
            language: document.getElementById("inp-edit-lang").value,
            instruct: document.getElementById("inp-edit-instruct").value.trim() || null,
            description: document.getElementById("inp-edit-desc").value.trim() || null,
            ref_text: document.getElementById("inp-edit-reftext").value.trim() || null,
          }),
        });
        document.getElementById("modal-edit-voice").hidden = true;
        this.state.voices = await apiJson("/api/voices");
        this.renderSelectedVoice();
        this.renderVoicesView();
        this.renderHistoryTab();
        showToast("Voz actualizada", "ok");
      } catch (err) {
        showToast(`Error actualizando voz: ${err.message}`, "error");
      } finally {
        btn.disabled = false;
      }
    });

    // Main player dock controls + scrub locking + zero overlap with previewAudio
    document.getElementById("btn-dock-play").addEventListener("click", () => {
      if (this.mainAudio.paused) {
        this.stopPreviewAudio();
        this.mainAudio.play().catch(() => {});
      } else {
        this.mainAudio.pause();
      }
    });
    this.mainAudio.addEventListener("play", () => {
      this.stopPreviewAudio();
      this.updatePlayIcon();
      this.renderHistoryTab();
    });
    this.mainAudio.addEventListener("pause", () => {
      this.updatePlayIcon();
      this.renderHistoryTab();
      this.highlightPlayingBreakdownRow(-1);
    });
    this.mainAudio.addEventListener("ended", () => {
      this.updatePlayIcon();
      this.renderHistoryTab();
      this.highlightPlayingBreakdownRow(-1);
    });
    this.mainAudio.addEventListener("loadedmetadata", () => {
      document.getElementById("dock-time-dur").textContent = formatClock(this.mainAudio.duration);
    });
    this.mainAudio.addEventListener("timeupdate", () => {
      const dur = this.mainAudio.duration || 0;
      const cur = this.mainAudio.currentTime || 0;
      this.highlightPlayingBreakdownRow(cur);
      if (this.isScrubbing) return;
      document.getElementById("dock-time-cur").textContent = formatClock(cur);
      if (dur > 0) {
        document.getElementById("dock-scrubber").value = Math.round((cur / dur) * 1000);
      }
    });

    const scrubber = document.getElementById("dock-scrubber");
    scrubber.addEventListener("pointerdown", () => {
      this.isScrubbing = true;
    });
    const endScrub = () => {
      this.isScrubbing = false;
    };
    scrubber.addEventListener("pointerup", endScrub);
    scrubber.addEventListener("pointercancel", endScrub);
    scrubber.addEventListener("input", (e) => {
      const dur = this.mainAudio.duration || 0;
      if (dur > 0) {
        const targetTime = (Number(e.target.value) / 1000) * dur;
        document.getElementById("dock-time-cur").textContent = formatClock(targetTime);
      }
    });
    scrubber.addEventListener("change", (e) => {
      const dur = this.mainAudio.duration || 0;
      if (dur > 0) {
        this.mainAudio.currentTime = (Number(e.target.value) / 1000) * dur;
      }
      this.isScrubbing = false;
    });

    document.getElementById("btn-toggle-breakdown").addEventListener("click", () => {
      const el = document.getElementById("acting-breakdown");
      el.hidden = !el.hidden;
    });

    // Doctor controls
    document.getElementById("btn-refresh-doctor").addEventListener("click", () => this.pollVramOnly());
    document.getElementById("btn-doctor-evict").addEventListener("click", () => this.handleEvictVram());

    // Global delegated clicks
    document.body.addEventListener("click", async (e) => {
      if (!e.target.closest(".split-btn-wrap") && !e.target.closest("#autotag-popover")) {
        this.setAutotagPopoverOpen(false);
      }
      if (!e.target.closest(".voice-pill-row")) {
        document.getElementById("voice-quick-menu").hidden = true;
      }

      const closeModalBtn = e.target.closest("[data-close-modal]");
      if (closeModalBtn) {
        if (this.state.micRecordingTarget) {
          this.stopMicRecording({ cancel: true });
        }
        const target = document.getElementById(closeModalBtn.dataset.closeModal);
        if (target) target.hidden = true;
        return;
      }

      const insertBtn = e.target.closest("[data-insert-tag]");
      if (insertBtn) {
        this.insertTagAtCaret(insertBtn.dataset.insertTag, {
          closePopover: true,
          showFeedback: true,
        });
        return;
      }

      const acBtn = e.target.closest("[data-ac-idx]");
      if (acBtn) {
        this.applyAutocomplete(Number(acBtn.dataset.acIdx));
        return;
      }

      // Clicking a niche pill inside the popover updates the niche & LUFS without overwriting text
      const nicheChoice = e.target.closest("[data-autotag-niche]");
      if (nicheChoice) {
        const chosen = nicheChoice.dataset.autotagNiche;
        this.state.autoTagNiche = chosen;
        document.querySelectorAll("[data-autotag-niche]").forEach((el) => {
          el.classList.toggle("active", el.dataset.autotagNiche === chosen);
        });
        const pb = this.state.playbooks.find((p) => p.id === chosen);
        const pill = document.getElementById("tts-niche-pill");
        if (pb) {
          pill.hidden = false;
          pill.textContent = pb.name;
        }
        this.updateMasterLufsLabel();
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
        return;
      }

      const quickVoice = e.target.closest("[data-select-voice]");
      if (quickVoice) {
        this.state.selectedVoiceId = quickVoice.dataset.selectVoice;
        document.getElementById("voice-quick-menu").hidden = true;
        this.applyVoiceTemperaturePreset(this.state.selectedVoiceId);
        this.renderSelectedVoice();
        this.renderVoicesView();
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
        return;
      }

      const pickerRow = e.target.closest("[data-pick-voice]");
      if (pickerRow && !e.target.closest("[data-action='preview-voice']")) {
        this.state.selectedVoiceId = pickerRow.dataset.pickVoice;
        document.getElementById("modal-voice-picker").hidden = true;
        this.applyVoiceTemperaturePreset(this.state.selectedVoiceId);
        this.renderSelectedVoice();
        this.renderVoicesView();
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
        return;
      }

      // Click anywhere on a breakdown row (except Re-tomar button) -> seek & play that phrase!
      const breakdownRow = e.target.closest(".breakdown-row[data-seg-start]");
      if (breakdownRow && !e.target.closest("[data-action='reroll-phrase']")) {
        const sec = Number(breakdownRow.dataset.segStart);
        if (Number.isFinite(sec)) {
          this.seekAndPlayMainAudio(sec);
          return;
        }
      }

      const btn = e.target.closest("button");
      if (!btn) return;

      if (btn.id === "btn-rail-evict") {
        await this.handleEvictVram();
        return;
      }

      const action = btn.dataset.action;
      if (action === "seek-phrase") {
        const sec = Number(btn.dataset.seekSec);
        if (Number.isFinite(sec)) this.seekAndPlayMainAudio(sec);
      } else if (action === "reroll-phrase") {
        const idx = Number(btn.dataset.phraseIndex);
        if (Number.isInteger(idx) && idx >= 1) {
          await this.handleRerollPhrase(idx);
        }
      } else if (action === "preview-voice") {
        this.togglePreviewAudio(btn.dataset.url);
      } else if (action === "use-voice") {
        this.state.selectedVoiceId = btn.dataset.voiceId;
        this.applyVoiceTemperaturePreset(this.state.selectedVoiceId);
        this.renderSelectedVoice();
        this.renderVoicesView();
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
        this.switchView("tts");
      } else if (action === "open-voice-pack") {
        this.openVoicePackModal(btn.dataset.voiceId);
      } else if (action === "record-pack-style") {
        await this.toggleMicRecording({
          mode: "pack",
          kind: "style",
          voiceId: btn.dataset.voiceId,
          key: btn.dataset.styleKey,
        });
      } else if (action === "record-pack-reaction") {
        await this.toggleMicRecording({
          mode: "pack",
          kind: "reaction",
          voiceId: btn.dataset.voiceId,
          key: btn.dataset.reactionKey,
        });
      } else if (action === "upload-pack-style") {
        this.state.packUploadTarget = {
          kind: "style",
          voiceId: btn.dataset.voiceId,
          key: btn.dataset.styleKey,
        };
        document.getElementById("inp-pack-file").click();
      } else if (action === "delete-pack-style") {
        try {
          await apiJson(
            `/api/voices/${encodeURIComponent(btn.dataset.voiceId)}/styles/${encodeURIComponent(btn.dataset.styleKey)}`,
            { method: "DELETE" }
          );
          this.state.voices = await apiJson("/api/voices");
          this.renderSelectedVoice();
          this.renderVoicesView();
          this.renderVoicePackModal();
          showToast(`Estilo "${btn.dataset.styleKey}" quitado`, "info");
        } catch (err) {
          showToast(`Error quitando estilo: ${err.message}`, "error");
        }
      } else if (action === "upload-pack-reaction") {
        this.state.packUploadTarget = {
          kind: "reaction",
          voiceId: btn.dataset.voiceId,
          key: btn.dataset.reactionKey,
        };
        document.getElementById("inp-pack-file").click();
      } else if (action === "train-voice-lora") {
        this.state.loraUploadVoiceId = btn.dataset.voiceId;
        const inp = document.getElementById("inp-lora-file");
        if (inp) inp.click();
      } else if (action === "delete-voice-lora") {
        try {
          await apiJson(`/api/voices/${encodeURIComponent(btn.dataset.voiceId)}/lora`, {
            method: "DELETE",
          });
          this.state.voices = await apiJson("/api/voices");
          this.renderSelectedVoice();
          this.renderVoicesView();
          this.renderVoicePackModal();
          showToast("LoRA quitado (voz vuelve a Base puro)", "info");
        } catch (err) {
          showToast(`Error quitando LoRA: ${err.message}`, "error");
        }
      } else if (action === "cancel-lora-job") {
        try {
          await apiJson(`/api/lora/jobs/${encodeURIComponent(btn.dataset.jobId)}/cancel`, {
            method: "POST",
          });
        } catch (err) {
          showToast(`Error cancelando LoRA: ${err.message}`, "error");
        }
      } else if (action === "delete-pack-reaction") {
        try {
          await apiJson(
            `/api/voices/${encodeURIComponent(btn.dataset.voiceId)}/reactions/${encodeURIComponent(btn.dataset.reactionKey)}`,
            { method: "DELETE" }
          );
          this.state.voices = await apiJson("/api/voices");
          this.renderSelectedVoice();
          this.renderVoicesView();
          this.renderVoicePackModal();
          showToast(`Reacción "${btn.dataset.reactionKey}" quitada`, "info");
        } catch (err) {
          showToast(`Error quitando reacción: ${err.message}`, "error");
        }
      } else if (action === "edit-voice") {
        this.openEditVoiceModal(btn.dataset.voiceId);
      } else if (action === "ask-delete-voice") {
        this.state.confirmDeleteVoiceId = btn.dataset.voiceId;
        this.renderVoicesView();
      } else if (action === "cancel-delete-voice") {
        this.state.confirmDeleteVoiceId = null;
        this.renderVoicesView();
      } else if (action === "confirm-delete-voice") {
        const vid = btn.dataset.voiceId;
        try {
          await apiJson(`/api/voices/${encodeURIComponent(vid)}`, { method: "DELETE" });
          this.state.confirmDeleteVoiceId = null;
          this.state.voices = await apiJson("/api/voices");
          if (this.state.selectedVoiceId === vid) {
            this.state.selectedVoiceId = this.state.voices[0]?.id || "";
          }
          this.renderSelectedVoice();
          this.renderVoicesView();
          showToast("Voz eliminada de la bóveda", "info");
        } catch (err) {
          showToast(`Error eliminando voz: ${err.message}`, "error");
        }
      } else if (action === "play-speech") {
        const sp = this.state.speeches.find((x) => x.id === btn.dataset.speechId);
        if (!sp) return;
        if (this.state.activeSpeech?.id === sp.id && !this.mainAudio.paused) {
          this.mainAudio.pause();
        } else if (this.state.activeSpeech?.id === sp.id && this.mainAudio.src) {
          this.stopPreviewAudio();
          this.mainAudio.play().catch(() => {});
        } else {
          this.loadSpeechIntoPlayer(sp, true);
        }
      } else if (action === "load-speech") {
        const sp = this.state.speeches.find((x) => x.id === btn.dataset.speechId);
        if (!sp) return;
        editor.focus();
        editor.select();
        const ok = document.execCommand && document.execCommand("insertText", false, sp.raw_tagged_text);
        if (!ok) editor.value = sp.raw_tagged_text;
        const voiceExists = this.state.voices.some((v) => v.id === sp.voice_id);
        let fallbackNotice = "";
        if (voiceExists) {
          this.state.selectedVoiceId = sp.voice_id;
        } else {
          this.state.selectedVoiceId = this.state.voices[0]?.id || "";
          fallbackNotice = " (la voz original fue eliminada, se usó la predeterminada)";
        }
        this.state.autoTagPassIndex = 0;
        this.state.lastAutoTagBaseProse = null;
        this.state.engine = sp.engine === "voxcpm2" ? "voxcpm2" : "qwen3_tts";
        this.state.autoTagNiche = sp.niche || "auto";
        this.state.detectedNicheId = sp.niche || "terror";
        if (sp.engine === "voxcpm2") {
          const qm = String(sp.quality_mode || "").toLowerCase();
          this.state.voxcpmQuality = ["fast", "studio", "ultra"].includes(qm) ? qm : "studio";
          const cfg = Number(sp.guidance_scale);
          this.state.voxcpmCfg = Number.isFinite(cfg) && cfg >= 1.3 && cfg <= 3.0 ? cfg : 2.0;
        } else {
          const cm = String(sp.quality_mode || "").match(/^continuous(?:_b(\d))?$/);
          const bm = String(sp.quality_mode || "").match(/^batch_(\d)$/);
          if (cm) {
            this.state.continuousTake = true;
            this.state.batchSize = cm[1] ? Number(cm[1]) : 2;
          } else if (bm) {
            this.state.continuousTake = false;
            this.state.batchSize = Number(bm[1]);
          } else {
            this.state.continuousTake = true;
            this.state.batchSize = 3;
          }
          const t = Number(sp.guidance_scale);
          this.state.temperature = Number.isFinite(t) && t >= 0.4 && t <= 1.1 ? t : 0.62;
        }
        this.state.speed = Number(sp.speed) || 1.00;
        this.state.masterEnabled = Boolean(sp.master_enabled);
        this.state.seed = sp.seed != null ? String(sp.seed) : "";

        document.querySelectorAll("[data-autotag-niche]").forEach((el) => {
          el.classList.toggle("active", el.dataset.autotagNiche === this.state.autoTagNiche);
        });
        this.renderSelectedVoice();
        this.updateControlVisuals();
        this.updateMasterLufsLabel();
        this.syncEditorVisuals();
        this.schedulePreviewParse();
        this.scheduleSaveDraft();
        showToast(`Texto y ajustes cargados en el editor${fallbackNotice}`, "info");
      } else if (action === "ask-delete-speech") {
        this.state.confirmDeleteSpeechId = btn.dataset.speechId;
        this.renderHistoryTab();
      } else if (action === "cancel-delete-speech") {
        this.state.confirmDeleteSpeechId = null;
        this.renderHistoryTab();
      } else if (action === "confirm-delete-speech") {
        const sid = btn.dataset.speechId;
        try {
          await apiJson(`/api/speeches/${encodeURIComponent(sid)}`, { method: "DELETE" });
          this.state.confirmDeleteSpeechId = null;
          this.state.speeches = this.state.speeches.filter((x) => x.id !== sid);
          if (this.state.activeSpeech?.id === sid) {
            this.stopMainAudioAndClearDock();
          }
          this.renderHistoryTab();
          showToast("Discurso eliminado", "info");
        } catch (err) {
          showToast(`Error eliminando: ${err.message}`, "error");
        }
      }
    });
  }
}

window.addEventListener("DOMContentLoaded", () => {
  const app = new VoiceStudioApp();
  app.init();
});
