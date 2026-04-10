<script lang="ts">
  import { jsPDF } from "jspdf";
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { onMount, onDestroy, tick } from "svelte";

  // -------------------------------------------------------------------------
  // State
  // -------------------------------------------------------------------------

  let meetingTitle = $state("Untitled Meeting");
  let isRecording = $state(false);
  let transcript = $state("");
  let recordingSeconds = $state(0);
  let audioLevel = $state(0);
  let audioLevelSmooth = $state(0);

  // AI
  type TabKey = "summary" | "action_items";
  let activeTab = $state<TabKey>("summary");
  let aiResults = $state<Record<TabKey, string>>({
    summary: "",
    action_items: "",
  });
  let aiProcessing = $state<Record<TabKey, boolean>>({
    summary: false,
    action_items: false,
  });
  let transcriptEditMode = $state(false);
  let transcriptDraft = $state("");
  let aiEditMode = $state<Record<TabKey, boolean>>({
    summary: false,
    action_items: false,
  });
  let aiDraft = $state<Record<TabKey, string>>({
    summary: "",
    action_items: "",
  });

  // Status bar
  let statusMsg = $state("");
  let statusType = $state<"info" | "success" | "error" | "processing">("info");
  let statusTimeout: ReturnType<typeof setTimeout> | null = null;
  let showExportMenu = $state(false);

  // Settings modal
  let showSettings = $state(false);
  let settingsTab = $state<"config" | "install">("install");
  let config = $state({
    whisper_path: "whisper-cli",
    whisper_model: "",
    llama_path: "llama-cli",
    llama_model: "",
  });

  // -----------------------------------------------------------------------
  // Installer state
  // -----------------------------------------------------------------------

  type DownloadId = "whisper" | "llama" | string;

  interface DownloadState {
    percent: number;
    done: boolean;
    error: string | null;
    path: string | null;
    active: boolean;
    file_size: number | null; // bytes on disk, populated after download/detection
  }

  function emptyDl(): DownloadState {
    return { percent: 0, done: false, error: null, path: null, active: false, file_size: null };
  }

  function formatBytes(bytes: number): string {
    if (bytes >= 1_073_741_824) return (bytes / 1_073_741_824).toFixed(1) + " GB";
    if (bytes >= 1_048_576) return (bytes / 1_048_576).toFixed(0) + " MB";
    return (bytes / 1024).toFixed(0) + " KB";
  }

  let dlState = $state<Record<DownloadId, DownloadState>>({
    whisper: emptyDl(),
    llama: emptyDl(),
    "whisper-small": emptyDl(),
    "whisper-medium": emptyDl(),
    "llama-3b": emptyDl(),
    "llama-7b": emptyDl(),
    "gemma-2b": emptyDl(),
    "qwen-1.5b": emptyDl(),
    "gemma-4-e2b": emptyDl(),
  });

  // Catalog of downloadable models
  const MODEL_CATALOG = [
    {
      id: "whisper-small",
      label: "Whisper Small",
      desc: "English + multilingual, 244 MB — good balance",
      url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
      filename: "ggml-small.bin",
      size: "244 MB",
      badge: "Whisper",
    },
    {
      id: "whisper-medium",
      label: "Whisper Medium",
      desc: "Highest quality transcription, 769 MB",
      url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
      filename: "ggml-medium.bin",
      size: "769 MB",
      badge: "Whisper",
    },
    {
      id: "qwen-1.5b",
      label: "Qwen2.5 1.5B",
      desc: "Fastest LLM, runs on any device, 986 MB",
      url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
      filename: "qwen2.5-1.5b-q4_k_m.gguf",
      size: "986 MB",
      badge: "LLM",
    },
    {
      id: "gemma-2b",
      label: "Gemma 3 2B",
      desc: "Great for summarization, 1.7 GB",
      url: "https://huggingface.co/google/gemma-3-2b-it-qat-q4_0-gguf/resolve/main/gemma-3-2b-it-q4_0.gguf",
      filename: "gemma-3-2b-q4_0.gguf",
      size: "1.7 GB",
      badge: "LLM",
    },
    {
      id: "llama-3b",
      label: "Llama 3.2 3B",
      desc: "Best quality/size tradeoff, 2.0 GB",
      url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
      filename: "llama-3.2-3b-q4_k_m.gguf",
      size: "2.0 GB",
      badge: "LLM",
    },
    {
      id: "llama-7b",
      label: "Mistral 7B",
      desc: "High quality, 4.1 GB — needs 8 GB RAM",
      url: "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
      filename: "mistral-7b-instruct-q4_k_m.gguf",
      size: "4.1 GB",
      badge: "LLM",
    },
    {
      id: "gemma-4-e2b",
      label: "Gemma 4 E2B",
      desc: "Google's latest multimodal model (text + image + audio), 3.1 GB",
      url: "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
      filename: "gemma-4-E2B-it-Q4_K_M.gguf",
      size: "3.1 GB",
      badge: "LLM",
    },
  ] as const;

  // -------------------------------------------------------------------------
  // Audio recording
  // -------------------------------------------------------------------------

  let audioContext: AudioContext | null = null;
  let mediaStream: MediaStream | null = null;
  let scriptProcessor: ScriptProcessorNode | null = null;
  let samples: Float32Array[] = [];       // new audio since last chunk
  let overlapBuffer: Float32Array | null = null; // tail of previous chunk for overlap
  let chunkTimer: ReturnType<typeof setInterval> | null = null;
  let clockTimer: ReturnType<typeof setInterval> | null = null;
  let canvasEl: HTMLCanvasElement | undefined = $state();
  let animFrameId = 0;

  const SAMPLE_RATE = 16000;
  const CHUNK_INTERVAL_MS = 5_000;   // send every 5 s — enough for Whisper to work reliably
  const OVERLAP_SAMPLES = Math.round(SAMPLE_RATE * 2); // 2s overlap to recover boundary words

  // -------------------------------------------------------------------------
  // Event listener teardowns
  // -------------------------------------------------------------------------

  type Unlisten = () => void;
  let unlisteners: Unlisten[] = [];
  let exportMenuEl: HTMLDivElement | undefined = $state();

  // -------------------------------------------------------------------------
  // Scroll refs
  // -------------------------------------------------------------------------

  let transcriptEl: HTMLDivElement | undefined = $state();

  // -------------------------------------------------------------------------
  // Lifecycle
  // -------------------------------------------------------------------------

  // Check whether whisper-cli / llama-cli are already on the system
  async function checkInstallations() {
    try {
      const status = await invoke<{
        whisper_path: string | null;
        llama_path: string | null;
        model_paths: Record<string, { path: string; size_bytes: number }>;
      }>("check_installations");

      if (status.whisper_path) {
        dlState["whisper"] = { percent: 100, done: true, error: null, path: status.whisper_path, active: false, file_size: null };
        config.whisper_path = status.whisper_path;
      }
      if (status.llama_path) {
        dlState["llama"] = { percent: 100, done: true, error: null, path: status.llama_path, active: false, file_size: null };
        config.llama_path = status.llama_path;
      }

      // Match already-downloaded model files against the catalog by filename
      for (const model of MODEL_CATALOG) {
        const info = status.model_paths[model.filename];
        if (info) {
          dlState[model.id] = { percent: 100, done: true, error: null, path: info.path, active: false, file_size: info.size_bytes };
          // Auto-fill config if this model is the active one
          if (model.badge === "Whisper" && !config.whisper_model) {
            config.whisper_model = info.path;
          } else if (model.badge === "LLM" && !config.llama_model) {
            config.llama_model = info.path;
          }
        }
      }

      // Push any newly-discovered paths to the Rust backend so they survive
      // without the user having to open Settings and click Save.
      await invoke("set_config", { config });
    } catch (_) {
      // silently ignore — not installed yet
    }
  }

  async function deleteModel(model: (typeof MODEL_CATALOG)[number]) {
    const wasPath = dlState[model.id]?.path;
    try {
      await invoke("delete_model", { filename: model.filename });
      dlState[model.id] = emptyDl();
      // Clear config if this was the active model
      if (config.whisper_model === wasPath) config.whisper_model = "";
      if (config.llama_model === wasPath) config.llama_model = "";
      await invoke("set_config", { config });
    } catch (e) {
      setStatus(String(e), "error");
    }
  }

  onMount(async () => {
    try {
      config = await invoke<typeof config>("get_config");
    } catch (_) {
      // defaults are fine
    }

    // Pre-populate install state if engines are already present
    await checkInstallations();

    unlisteners.push(
      await listen<{ chunk: string; full: string }>(
        "transcript-chunk",
        async (e) => {
          transcript = e.payload.full;
          if (transcriptEditMode) {
            transcriptDraft = e.payload.full;
          }
          await tick();
          if (transcriptEl) {
            transcriptEl.scrollTop = transcriptEl.scrollHeight;
          }
        }
      )
    );

    unlisteners.push(
      await listen<{ text: string; done: boolean; promptType: TabKey }>(
        "llm-chunk",
        (e) => {
          const { text, done, promptType } = e.payload;
          if (done) {
            aiProcessing[promptType] = false;
            setStatus("Done", "success");
          } else {
            aiResults[promptType] += text;
            if (aiEditMode[promptType]) {
              aiDraft[promptType] += text;
            }
          }
        }
      )
    );

    unlisteners.push(
      await listen<{ message: string; type: string }>("status", (e) => {
        setStatus(e.payload.message, e.payload.type as typeof statusType);
      })
    );

    // download-progress events from installer
    unlisteners.push(
      await listen<{
        id: string;
        downloaded: number;
        total: number;
        percent: number;
        done: boolean;
        error: string | null;
        path: string | null;
      }>("download-progress", (e) => {
        const { id, percent, done, error, path, downloaded, total } = e.payload;
        const file_size = done && !error ? (total > 0 ? total : downloaded) : null;
        dlState[id] = { percent, done, error, path, active: !done, file_size };

        if (done && !error && path) {
          // Auto-fill config paths
          if (id === "whisper") {
            config.whisper_path = path;
          } else if (id === "llama") {
            config.llama_path = path;
          } else if (id.startsWith("whisper-")) {
            config.whisper_model = path;
          } else {
            config.llama_model = path;
          }
          setStatus(`Installed: ${id}`, "success");
        } else if (done && error) {
          setStatus(`Install failed: ${error}`, "error");
        }
      })
    );

    startWaveformAnimation();

    document.addEventListener("mousedown", handleDocumentMouseDown);
  });

  onDestroy(() => {
    unlisteners.forEach((fn) => fn());
    stopRecording();
    cancelAnimationFrame(animFrameId);
    document.removeEventListener("mousedown", handleDocumentMouseDown);
  });

  function handleDocumentMouseDown(e: MouseEvent) {
    if (!showExportMenu) return;
    const target = e.target as Node;
    if (exportMenuEl && !exportMenuEl.contains(target)) {
      showExportMenu = false;
    }
  }

  // -------------------------------------------------------------------------
  // Status helper
  // -------------------------------------------------------------------------

  function setStatus(
    msg: string,
    type: "info" | "success" | "error" | "processing" = "info"
  ) {
    statusMsg = msg;
    statusType = type;
    if (statusTimeout) clearTimeout(statusTimeout);
    if (type !== "processing") {
      statusTimeout = setTimeout(() => {
        statusMsg = "";
      }, 4000);
    }
  }

  // -------------------------------------------------------------------------
  // Recording control
  // -------------------------------------------------------------------------

  async function toggleRecording() {
    if (isRecording) {
      await stopRecording();
    } else {
      await startRecording();
    }
  }

  async function startRecording() {
    // Guard: mediaDevices can be undefined on macOS before microphone permission is granted.
    // After the first tauri dev rebuild with the embedded Info.plist the OS will show the dialog.
    if (!navigator?.mediaDevices?.getUserMedia) {
      setStatus(
        "Microphone API unavailable. On macOS, rebuild with 'bun run tauri dev' once, then approve the permission prompt. If it persists, go to System Preferences → Privacy & Security → Microphone and enable Lontar.",
        "error"
      );
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: SAMPLE_RATE,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });

      audioContext = new AudioContext({ sampleRate: SAMPLE_RATE });
      const source = audioContext.createMediaStreamSource(mediaStream);
      scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);
      samples = [];

      scriptProcessor.onaudioprocess = (e) => {
        const ch = e.inputBuffer.getChannelData(0);
        const copy = new Float32Array(ch.length);
        copy.set(ch);
        samples.push(copy);

        // RMS level for waveform
        let sum = 0;
        for (let i = 0; i < ch.length; i++) sum += ch[i] * ch[i];
        audioLevel = Math.sqrt(sum / ch.length);
      };

      source.connect(scriptProcessor);
      scriptProcessor.connect(audioContext.destination);

      isRecording = true;
      recordingSeconds = 0;

      clockTimer = setInterval(() => recordingSeconds++, 1000);

      chunkTimer = setInterval(async () => {
        if (samples.length > 0) await sendChunk(true);
      }, CHUNK_INTERVAL_MS);

      setStatus("Recording started", "info");
    } catch (err) {
      setStatus(`Microphone error: ${err}`, "error");
    }
  }

  async function stopRecording() {
    if (!isRecording) return;

    if (chunkTimer) clearInterval(chunkTimer);
    if (clockTimer) clearInterval(clockTimer);
    chunkTimer = null;
    clockTimer = null;

    // Send remaining audio
    if (samples.length > 0) await sendChunk(true);

    scriptProcessor?.disconnect();
    await audioContext?.close();
    mediaStream?.getTracks().forEach((t) => t.stop());

    scriptProcessor = null;
    audioContext = null;
    mediaStream = null;
    samples = [];
    overlapBuffer = null;
    audioLevel = 0;
    isRecording = false;

    setStatus("Recording stopped", "success");
  }

  async function sendChunk(append: boolean) {
    if (samples.length === 0) return;

    const snap = [...samples];
    samples = [];

    // Combine accumulated samples into one flat array
    const newLen = snap.reduce((n, a) => n + a.length, 0);
    const newAudio = new Float32Array(newLen);
    let off = 0;
    for (const a of snap) { newAudio.set(a, off); off += a.length; }

    // Prepend overlap from previous chunk so boundary words are not lost
    let combined: Float32Array;
    if (overlapBuffer && overlapBuffer.length > 0) {
      combined = new Float32Array(overlapBuffer.length + newAudio.length);
      combined.set(overlapBuffer, 0);
      combined.set(newAudio, overlapBuffer.length);
    } else {
      combined = newAudio;
    }

    // Save the tail of the NEW audio (not the full combined) as next overlap
    overlapBuffer = newAudio.length >= OVERLAP_SAMPLES
      ? newAudio.slice(newAudio.length - OVERLAP_SAMPLES)
      : newAudio.slice();

    const wav = encodeWAV(combined, SAMPLE_RATE);
    const b64 = uint8ToBase64(wav);

    try {
      await invoke("transcribe_chunk", { wavBase64: b64, append });
    } catch (err) {
      setStatus(`Transcription failed: ${err}`, "error");
    }
  }

  // -------------------------------------------------------------------------
  // WAV encoder (mono, 32-bit float PCM)
  // -------------------------------------------------------------------------

  function encodeWAV(pcm: Float32Array, sampleRate: number): Uint8Array {
    // 16-bit PCM — standard format expected by whisper.cpp, half the size of float32
    const dataLen = pcm.length * 2;
    const buf = new ArrayBuffer(44 + dataLen);
    const v = new DataView(buf);

    const w = (off: number, s: string) => {
      for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
    };

    w(0, "RIFF");
    v.setUint32(4, 36 + dataLen, true);
    w(8, "WAVE");
    w(12, "fmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); // PCM
    v.setUint16(22, 1, true); // mono
    v.setUint32(24, sampleRate, true);
    v.setUint32(28, sampleRate * 2, true); // byte rate
    v.setUint16(32, 2, true);             // block align
    v.setUint16(34, 16, true);            // bits per sample
    w(36, "data");
    v.setUint32(40, dataLen, true);

    // Clamp and convert float32 → int16
    for (let i = 0; i < pcm.length; i++) {
      const s = Math.max(-1, Math.min(1, pcm[i]));
      v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }

    return new Uint8Array(buf);
  }

  function uint8ToBase64(bytes: Uint8Array): string {
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin);
  }

  // -------------------------------------------------------------------------
  // Canvas waveform animation
  // -------------------------------------------------------------------------

  function startWaveformAnimation() {
    const draw = () => {
      animFrameId = requestAnimationFrame(draw);
      if (!canvasEl) return;

      const ctx = canvasEl.getContext("2d")!;
      const W = canvasEl.width;
      const H = canvasEl.height;

      // Smooth the level
      audioLevelSmooth = audioLevel * 0.25 + audioLevelSmooth * 0.75;

      ctx.clearRect(0, 0, W, H);

      const bars = 36;
      const gap = 3;
      const barW = (W - gap * (bars - 1)) / bars;
      const now = Date.now() / 1000;

      for (let i = 0; i < bars; i++) {
        const x = i * (barW + gap);
        const wave =
          Math.sin(i * 0.6 + now * 3) * 0.4 +
          Math.sin(i * 1.2 + now * 2) * 0.3 +
          0.3;

        const h = isRecording
          ? Math.max(3, audioLevelSmooth * H * 1.8 * wave + 4)
          : Math.max(3, Math.sin(i * 0.5) * 6 + 7);

        const alpha = isRecording ? 0.5 + audioLevelSmooth * 1.5 : 0.25;
        const r = isRecording ? 255 : 150;
        const g = isRecording ? 80 : 130;
        const b2 = isRecording ? 80 : 255;

        ctx.fillStyle = `rgba(${r},${g},${b2},${Math.min(alpha, 0.9)})`;
        ctx.beginPath();
        if (ctx.roundRect) {
          ctx.roundRect(x, (H - h) / 2, barW, h, 2);
        } else {
          ctx.rect(x, (H - h) / 2, barW, h);
        }
        ctx.fill();
      }
    };

    draw();
  }

  // -------------------------------------------------------------------------
  // LLM helpers
  // -------------------------------------------------------------------------

  async function runAI(tab: TabKey) {
    if (!transcript.trim()) {
      setStatus("Record and transcribe something first", "error");
      return;
    }
    aiEditMode[tab] = false;
    aiDraft[tab] = "";
    aiResults[tab] = "";
    aiProcessing[tab] = true;
    activeTab = tab;

    try {
      await invoke("process_with_llm", {
        transcript,
        promptType: tab,
      });
    } catch (err) {
      aiProcessing[tab] = false;
      setStatus(`Error: ${err}`, "error");
    }
  }

  async function runAllAI() {
    if (!transcript.trim()) {
      setStatus("Record and transcribe something first", "error");
      return;
    }
    await runAI("summary");
    await runAI("action_items");
  }

  // -------------------------------------------------------------------------
  // Clear
  // -------------------------------------------------------------------------

  async function clearAll() {
    await invoke("clear_transcript");
    transcript = "";
    transcriptDraft = "";
    transcriptEditMode = false;
    aiResults = { summary: "", action_items: "" };
    aiDraft = { summary: "", action_items: "" };
    aiEditMode = { summary: false, action_items: false };
    recordingSeconds = 0;
    setStatus("Cleared", "info");
  }

  // -------------------------------------------------------------------------
  // Settings
  // -------------------------------------------------------------------------

  async function saveSettings() {
    await invoke("set_config", { config });
    showSettings = false;
    setStatus("Settings saved", "success");
  }

  // -------------------------------------------------------------------------
  // Installer actions
  // -------------------------------------------------------------------------

  async function installWhisper() {
    if (dlState["whisper"].done && !dlState["whisper"].error) return; // already installed
    dlState["whisper"] = { ...emptyDl(), active: true };
    try {
      await invoke("install_whisper");
    } catch (e) {
      dlState["whisper"] = { ...emptyDl(), done: true, error: String(e) };
      setStatus(`whisper.cpp install error: ${e}`, "error");
    }
  }

  async function installLlama() {
    if (dlState["llama"].done && !dlState["llama"].error) return; // already installed
    dlState["llama"] = { ...emptyDl(), active: true };
    try {
      await invoke("install_llama");
    } catch (e) {
      dlState["llama"] = { ...emptyDl(), done: true, error: String(e) };
      setStatus(`llama.cpp install error: ${e}`, "error");
    }
  }

  async function downloadModel(model: (typeof MODEL_CATALOG)[number]) {
    dlState[model.id] = { ...emptyDl(), active: true };
    try {
      await invoke("download_model", {
        spec: {
          id: model.id,
          url: model.url,
          filename: model.filename,
        },
      });
    } catch (e) {
      dlState[model.id] = { ...emptyDl(), done: true, error: String(e) };
      setStatus(`Model download error: ${e}`, "error");
    }
  }

  // -------------------------------------------------------------------------
  // Utilities
  // -------------------------------------------------------------------------

  function formatTime(s: number): string {
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    if (h > 0)
      return `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
    return `${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
  }

  function copyText(text: string) {
    navigator.clipboard.writeText(text);
    setStatus("Copied to clipboard", "success");
  }

  function startTranscriptEdit() {
    transcriptDraft = transcript;
    transcriptEditMode = true;
  }

  function saveTranscriptEdit() {
    transcript = transcriptDraft.trim();
    transcriptEditMode = false;
    setStatus("Transcript updated", "success");
  }

  function cancelTranscriptEdit() {
    transcriptDraft = transcript;
    transcriptEditMode = false;
  }

  function startAiEdit(tab: TabKey) {
    aiDraft[tab] = aiResults[tab];
    aiEditMode[tab] = true;
  }

  function saveAiEdit(tab: TabKey) {
    aiResults[tab] = aiDraft[tab].trim();
    aiEditMode[tab] = false;
    setStatus(`${tab.replace("_", " ")} updated`, "success");
  }

  function cancelAiEdit(tab: TabKey) {
    aiDraft[tab] = aiResults[tab];
    aiEditMode[tab] = false;
  }

  function escapeHtml(input: string): string {
    return input
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function renderInlineMarkdown(input: string): string {
    let out = escapeHtml(input);
    out = out.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*(.+?)\*/g, "<em>$1</em>");
    out = out.replace(/`(.+?)`/g, "<code>$1</code>");
    out = out.replace(
      /\[(.*?)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noreferrer">$1</a>'
    );
    return out;
  }

  function markdownToHtml(md: string): string {
    const blocks = md.replace(/\r\n/g, "\n").split(/\n{2,}/);
    const html: string[] = [];

    for (const rawBlock of blocks) {
      const block = rawBlock.trim();
      if (!block) continue;

      if (block.startsWith("```") && block.endsWith("```")) {
        const code = block.replace(/^```[a-zA-Z0-9_-]*\n?/, "").replace(/```$/, "");
        html.push(`<pre><code>${escapeHtml(code.trim())}</code></pre>`);
        continue;
      }

      const lines = block.split("\n");

      let paragraph: string[] = [];
      let listType: "ul" | "ol" | null = null;
      let listItems: string[] = [];

      const flushParagraph = () => {
        if (paragraph.length === 0) return;
        html.push(`<p>${paragraph.map((line) => renderInlineMarkdown(line)).join("<br />")}</p>`);
        paragraph = [];
      };

      const flushList = () => {
        if (!listType || listItems.length === 0) {
          listType = null;
          listItems = [];
          return;
        }
        html.push(`<${listType}>${listItems.join("")}</${listType}>`);
        listType = null;
        listItems = [];
      };

      for (const rawLine of lines) {
        const line = rawLine.trim();

        if (!line) {
          flushParagraph();
          flushList();
          continue;
        }

        const heading = line.match(/^(#{1,6})\s+(.*)$/);
        if (heading) {
          flushParagraph();
          flushList();
          const level = heading[1].length;
          html.push(`<h${level}>${renderInlineMarkdown(heading[2])}</h${level}>`);
          continue;
        }

        const ul = line.match(/^[-*]\s+(.*)$/);
        if (ul) {
          flushParagraph();
          if (listType !== "ul") {
            flushList();
            listType = "ul";
          }
          listItems.push(`<li>${renderInlineMarkdown(ul[1])}</li>`);
          continue;
        }

        const ol = line.match(/^\d+\.\s+(.*)$/);
        if (ol) {
          flushParagraph();
          if (listType !== "ol") {
            flushList();
            listType = "ol";
          }
          listItems.push(`<li>${renderInlineMarkdown(ol[1])}</li>`);
          continue;
        }

        flushList();
        paragraph.push(line);
      }

      flushParagraph();
      flushList();
    }

    return html.join("\n");
  }

  function hasExportData(): boolean {
    return Boolean(aiResults.summary.trim() || aiResults.action_items.trim());
  }

  function safeExportNameBase(): string {
    return (meetingTitle.trim() || "meeting-notes")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/(^-|-$)/g, "") || "meeting-notes";
  }

  function combinedMarkdown(): string {
    const title = meetingTitle.trim() || "Meeting Notes";
    const generatedAt = new Date().toLocaleString();
    const summary = aiResults.summary.trim() || "_(No summary + key points yet)_";
    const actionItems = aiResults.action_items.trim() || "_(No action items yet)_";

    return [
      `# ${title}`,
      `Generated: ${generatedAt}`,
      "",
      "## Summary + Key Points",
      "",
      summary,
      "",
      "\\newpage",
      "",
      "## Action Items",
      "",
      actionItems,
      "",
    ].join("\n");
  }

  function stripMarkdownForPdf(md: string): string {
    return md
      .replace(/```[\s\S]*?```/g, (block) => block.replace(/```/g, ""))
      .replace(/^#{1,6}\s+/gm, "")
      .replace(/\*\*(.+?)\*\*/g, "$1")
      .replace(/\*(.+?)\*/g, "$1")
      .replace(/`(.+?)`/g, "$1")
      .replace(/\[(.*?)\]\((.*?)\)/g, "$1 ($2)")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  async function saveBlobFile(filename: string, blob: Blob): Promise<"picker" | "downloads"> {
    const picker = (window as Window & {
      showSaveFilePicker?: (opts: unknown) => Promise<{
        createWritable: () => Promise<{ write: (b: Blob) => Promise<void>; close: () => Promise<void> }>;
      }>;
    }).showSaveFilePicker;

    if (picker) {
      try {
        const ext = filename.toLowerCase().endsWith(".pdf") ? "pdf" : "md";
        const mime = ext === "pdf" ? "application/pdf" : "text/markdown";
        const handle = await picker({
          suggestedName: filename,
          types: [
            {
              description: ext === "pdf" ? "PDF document" : "Markdown document",
              accept: { [mime]: [`.${ext}`] },
            },
          ],
        });
        const writable = await handle.createWritable();
        await writable.write(blob);
        await writable.close();
        return "picker";
      } catch {
        // User cancelled or picker unavailable in current WebView policy.
      }
    }

    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    return "downloads";
  }

  async function exportMarkdown() {
    if (!hasExportData()) {
      setStatus("Generate AI analysis first", "error");
      return;
    }
    const filename = `${safeExportNameBase()}.md`;
    const blob = new Blob([combinedMarkdown()], { type: "text/markdown;charset=utf-8" });
    const mode = await saveBlobFile(filename, blob);
    setStatus(
      mode === "picker"
        ? `Markdown saved: ${filename}`
        : `Markdown downloaded: ${filename} (check Downloads folder)`,
      "success"
    );
  }

  async function exportPdf() {
    if (!hasExportData()) {
      setStatus("Generate AI analysis first", "error");
      return;
    }

    const doc = new jsPDF({ unit: "mm", format: "a4", compress: true });
    const margin = 16;
    const pageW = doc.internal.pageSize.getWidth();
    const pageH = doc.internal.pageSize.getHeight();
    const contentW = pageW - margin * 2;

    const sections = [
      {
        title: "Summary + Key Points",
        content: stripMarkdownForPdf(aiResults.summary.trim() || "(No summary + key points yet)"),
      },
      {
        title: "Action Items",
        content: stripMarkdownForPdf(aiResults.action_items.trim() || "(No action items yet)"),
      },
    ];

    const title = meetingTitle.trim() || "Meeting Notes";
    sections.forEach((section, sectionIndex) => {
      if (sectionIndex > 0) doc.addPage();

      let y = margin;
      if (sectionIndex === 0) {
        doc.setFont("helvetica", "bold");
        doc.setFontSize(18);
        doc.text(title, margin, y);
        y += 8;
        doc.setFont("helvetica", "normal");
        doc.setFontSize(10);
        doc.setTextColor(90);
        doc.text(`Generated: ${new Date().toLocaleString()}`, margin, y);
        doc.setTextColor(20);
        y += 10;
      }

      doc.setFont("helvetica", "bold");
      doc.setFontSize(15);
      doc.text(section.title, margin, y);
      y += 8;

      doc.setFont("helvetica", "normal");
      doc.setFontSize(11);
      const lines = doc.splitTextToSize(section.content, contentW) as string[];
      for (const line of lines) {
        if (y > pageH - margin) {
          doc.addPage();
          y = margin;
        }
        doc.text(line, margin, y);
        y += 5.8;
      }
    });

    const pdfBlob = doc.output("blob");
    const filename = `${safeExportNameBase()}.pdf`;
    const mode = await saveBlobFile(filename, pdfBlob);
    setStatus(
      mode === "picker"
        ? `PDF saved: ${filename}`
        : `PDF downloaded: ${filename} (check Downloads folder)`,
      "success"
    );
  }

  function onExportMenuClick(type: "pdf" | "md") {
    showExportMenu = false;
    if (type === "pdf") {
      void exportPdf();
    } else {
      void exportMarkdown();
    }
  }

  const tabs: { key: TabKey; label: string; icon: string }[] = [
    { key: "summary", label: "Summary + Key Points", icon: "◈" },
    { key: "action_items", label: "Action Items", icon: "✦" },
  ];
</script>

<!-- =========================================================================
     MARKUP
     ========================================================================= -->

<div class="app">
  <!-- Background mesh -->
  <div class="bg-mesh" aria-hidden="true"></div>

  <!-- ── Header ── -->
  <header class="header glass">
    <div class="header-left">
      <span class="logo">
        <svg class="logo-mark" width="34" height="34" viewBox="0 0 100 100" fill="none" aria-hidden="true">
          <rect x="15" y="8" width="30" height="84" rx="15" stroke="#127fc6" stroke-width="12" />
          <rect x="15" y="68" width="78" height="24" rx="12" stroke="#1ab5df" stroke-width="12" />
        </svg>
        Lontar
      </span>
      <input
        class="title-input"
        bind:value={meetingTitle}
        placeholder="Meeting title…"
        aria-label="Meeting title"
      />
    </div>

    <div class="header-right">
      {#if statusMsg}
        <div class="status-pill status-{statusType}">
          {#if statusType === "processing"}
            <span class="spinner" aria-hidden="true"></span>
          {/if}
          {statusMsg}
        </div>
      {/if}

      <button
        class="icon-btn"
        onclick={() => { showSettings = !showSettings; if (showSettings) checkInstallations(); }}
        title="Settings"
        aria-label="Open settings"
      >
        <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
          <path
            d="M19.14 12.94c.04-.3.06-.61.06-.94 0-.32-.02-.64-.07-.94l2.03-1.58a.49.49 0 0 0 .12-.61l-1.92-3.32a.49.49 0 0 0-.59-.22l-2.39.96a6.97 6.97 0 0 0-1.62-.94l-.36-2.54a.484.484 0 0 0-.48-.41h-3.84c-.24 0-.43.17-.47.41l-.36 2.54c-.59.24-1.13.57-1.62.94l-2.39-.96c-.22-.08-.47 0-.59.22L2.74 8.87c-.12.21-.08.47.12.61l2.03 1.58c-.05.3-.09.63-.09.94s.02.64.07.94l-2.03 1.58a.49.49 0 0 0-.12.61l1.92 3.32c.12.22.37.29.59.22l2.39-.96c.5.38 1.03.7 1.62.94l.36 2.54c.05.24.24.41.48.41h3.84c.24 0 .44-.17.47-.41l.36-2.54c.59-.24 1.13-.56 1.62-.94l2.39.96c.22.08.47 0 .59-.22l1.92-3.32c.12-.22.07-.47-.12-.61l-2.01-1.58zM12 15.6c-1.98 0-3.6-1.62-3.6-3.6s1.62-3.6 3.6-3.6 3.6 1.62 3.6 3.6-1.62 3.6-3.6 3.6z"
          />
        </svg>
      </button>
    </div>
  </header>

  <!-- ── Main grid ── -->
  <main class="main-grid">
    <!-- ── Left column: recording + transcript ── -->
    <div class="left-col">
      <!-- Recording panel -->
      <section class="glass-card recording-panel">
        <div class="rec-row">
          <!-- Mic button -->
          <button
            class="mic-btn {isRecording ? 'recording' : ''}"
            onclick={toggleRecording}
            title={isRecording ? "Stop recording" : "Start recording"}
            aria-label={isRecording ? "Stop recording" : "Start recording"}
          >
            {#if isRecording}
              <!-- Stop icon -->
              <svg width="26" height="26" viewBox="0 0 24 24" fill="currentColor">
                <rect x="6" y="6" width="12" height="12" rx="2" />
              </svg>
            {:else}
              <!-- Mic icon -->
              <svg width="28" height="28" viewBox="0 0 24 24" fill="currentColor">
                <path
                  d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"
                />
                <path
                  d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"
                />
              </svg>
            {/if}
          </button>

          <!-- Timer + waveform -->
          <div class="rec-info">
            <div class="rec-timer {isRecording ? 'active' : ''}">
              {#if isRecording}
                <span class="rec-dot" aria-hidden="true"></span>
              {/if}
              {formatTime(recordingSeconds)}
            </div>
            <canvas
              bind:this={canvasEl}
              width="320"
              height="52"
              class="waveform"
              aria-label="Audio waveform"
            ></canvas>
          </div>

          <!-- Action buttons -->
          <div class="rec-actions">
            {#if !isRecording && transcript}
              <button
                class="pill-btn pill-primary"
                onclick={runAllAI}
                title="Generate all AI analysis"
              >
                ✦ Analyze
              </button>
            {/if}
            {#if transcript}
              <button
                class="pill-btn pill-ghost"
                onclick={clearAll}
                title="Clear everything"
              >
                Clear
              </button>
            {/if}
          </div>
        </div>
      </section>

      <!-- Transcript panel -->
      <section class="glass-card transcript-panel">
        <div class="panel-header">
          <span class="panel-title">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" style="opacity:.6">
              <path d="M3 18h18v-2H3v2zm0-5h18v-2H3v2zm0-7v2h18V6H3z" />
            </svg>
            Transcript
          </span>
          {#if transcript}
            <div class="panel-actions">
              {#if transcriptEditMode}
                <button
                  class="pill-btn pill-primary small"
                  onclick={saveTranscriptEdit}
                  disabled={isRecording}
                >
                  Save
                </button>
                <button
                  class="pill-btn pill-ghost small"
                  onclick={cancelTranscriptEdit}
                  disabled={isRecording}
                >
                  Cancel
                </button>
              {:else}
                <button
                  class="pill-btn pill-ghost small"
                  onclick={startTranscriptEdit}
                  disabled={isRecording}
                >
                  Edit
                </button>
                <button
                  class="icon-btn small"
                  onclick={() => copyText(transcript)}
                  title="Copy transcript"
                  aria-label="Copy transcript"
                >
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                    <path
                      d="M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z"
                    />
                  </svg>
                </button>
              {/if}
            </div>
          {/if}
        </div>

        <div class="transcript-body" bind:this={transcriptEl}>
          {#if transcript}
            {#if transcriptEditMode}
              <textarea
                class="inline-editor"
                bind:value={transcriptDraft}
                placeholder="Edit transcript as markdown..."
              ></textarea>
            {:else}
              <div class="markdown-view transcript-text">{@html markdownToHtml(transcript)}</div>
            {/if}
          {:else}
            <div class="empty-state">
              <svg width="38" height="38" viewBox="0 0 24 24" fill="currentColor" style="opacity:.2">
                <path
                  d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"
                />
                <path
                  d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"
                />
              </svg>
              <p>Press the mic button to start recording.<br />Transcript will appear here in real time.</p>
            </div>
          {/if}
        </div>
      </section>
    </div>

    <!-- ── Right column: AI analysis ── -->
    <aside class="glass-card ai-panel">
      <div class="panel-header">
        <span class="panel-title">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" style="opacity:.6">
            <path
              d="M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zm-7 14l-5-5 1.41-1.41L12 14.17l7.59-7.59L21 8l-9 9z"
            />
          </svg>
          AI Analysis
        </span>
        <div class="panel-actions" bind:this={exportMenuEl}>
          <div class="export-menu-wrap">
            <button
              class="pill-btn pill-primary small"
              onclick={() => (showExportMenu = !showExportMenu)}
              disabled={!hasExportData()}
            >
              Export ▾
            </button>
            {#if showExportMenu}
              <div class="export-menu" role="menu">
                <button class="export-menu-item" onclick={() => onExportMenuClick("pdf")}>Export as PDF</button>
                <button class="export-menu-item" onclick={() => onExportMenuClick("md")}>Export as Markdown</button>
              </div>
            {/if}
          </div>
        </div>
      </div>

      <!-- Tabs -->
      <div class="ai-tabs" role="tablist">
        {#each tabs as tab}
          <button
            class="tab-btn {activeTab === tab.key ? 'active' : ''}"
            role="tab"
            aria-selected={activeTab === tab.key}
            onclick={() => (activeTab = tab.key)}
          >
            <span class="tab-icon">{tab.icon}</span>
            {tab.label}
            {#if aiProcessing[tab.key]}
              <span class="spinner small" aria-hidden="true"></span>
            {/if}
          </button>
        {/each}
      </div>

      <!-- Tab content -->
      {#each tabs as tab}
        {#if activeTab === tab.key}
          <div class="ai-content" role="tabpanel">
            {#if aiResults[tab.key]}
              <div class="ai-result-wrapper">
                {#if aiEditMode[tab.key]}
                  <textarea
                    class="inline-editor"
                    bind:value={aiDraft[tab.key]}
                    placeholder="Edit analysis as markdown..."
                  ></textarea>
                {:else}
                  <div class="markdown-view ai-result">{@html markdownToHtml(aiResults[tab.key])}</div>
                {/if}
              </div>
              <div class="ai-footer">
                {#if aiEditMode[tab.key]}
                  <button
                    class="pill-btn pill-primary small"
                    onclick={() => saveAiEdit(tab.key)}
                    disabled={aiProcessing[tab.key]}
                  >
                    Save
                  </button>
                  <button
                    class="pill-btn pill-ghost small"
                    onclick={() => cancelAiEdit(tab.key)}
                    disabled={aiProcessing[tab.key]}
                  >
                    Cancel
                  </button>
                {:else}
                  <button
                    class="pill-btn pill-ghost small"
                    onclick={() => copyText(aiResults[tab.key])}
                  >
                    Copy
                  </button>
                  <button
                    class="pill-btn pill-ghost small"
                    onclick={() => startAiEdit(tab.key)}
                    disabled={aiProcessing[tab.key]}
                  >
                    Edit
                  </button>
                  <button
                    class="pill-btn pill-ghost small"
                    onclick={() => runAI(tab.key)}
                    disabled={aiProcessing[tab.key]}
                  >
                    Regenerate
                  </button>
                {/if}
              </div>
            {:else if aiProcessing[tab.key]}
              <div class="ai-loading">
                <div class="loading-dots" aria-label="Processing">
                  <span></span><span></span><span></span>
                </div>
                <p>Generating {tab.label.toLowerCase()}…</p>
              </div>
            {:else}
              <div class="empty-state centered">
                <svg width="34" height="34" viewBox="0 0 24 24" fill="currentColor" style="opacity:.18">
                  <path
                    d="M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zm-7 14l-5-5 1.41-1.41L12 14.17l7.59-7.59L21 8l-9 9z"
                  />
                </svg>
                <p>
                  {transcript
                    ? `Click to generate ${tab.label.toLowerCase()}`
                    : "Record a meeting first"}
                </p>
                {#if transcript}
                  <button
                    class="pill-btn pill-primary"
                    onclick={() => runAI(tab.key)}
                    disabled={aiProcessing[tab.key]}
                  >
                    ✦ Generate {tab.label}
                  </button>
                {/if}
              </div>
            {/if}
          </div>
        {/if}
      {/each}
    </aside>
  </main>
</div>

<!-- =========================================================================
     SETTINGS MODAL
     ========================================================================= -->

{#if showSettings}
  <!-- svelte-ignore a11y_click_events_have_key_events a11y_no_static_element_interactions -->
  <div class="modal-backdrop" onclick={() => (showSettings = false)}></div>
  <div class="modal glass" role="dialog" aria-modal="true" aria-label="Settings">
    <!-- Header -->
    <div class="modal-header">
      <h2>Settings</h2>
      <button
        class="icon-btn"
        onclick={() => (showSettings = false)}
        aria-label="Close settings"
      >
        <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
          <path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z" />
        </svg>
      </button>
    </div>

    <!-- Settings tabs -->
    <div class="settings-tabs">
      <button
        class="stab {settingsTab === 'install' ? 'active' : ''}"
        onclick={() => (settingsTab = 'install')}
      >⬇ Install</button>
      <button
        class="stab {settingsTab === 'config' ? 'active' : ''}"
        onclick={() => (settingsTab = 'config')}
      >⚙ Config</button>
    </div>

    <!-- ── Install tab ── -->
    {#if settingsTab === 'install'}
      <div class="modal-body install-tab">

        <!-- Engines section -->
        <div class="install-section-label">AI Engines</div>
        <div class="install-cards">

          <!-- whisper.cpp card -->
          <div class="install-card">
            <div class="install-card-icon whisper-icon">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"/>
                <path d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"/>
              </svg>
            </div>
            <div class="install-card-info">
              <div class="install-card-name">whisper.cpp</div>
              <div class="install-card-desc">Speech-to-text engine • macOS (Homebrew) • Windows</div>
              {#if dlState.whisper.done && !dlState.whisper.error && dlState.whisper.path}
                <div class="install-path">{dlState.whisper.path}</div>
              {/if}
              {#if dlState.whisper.error}
                <div class="install-error">{dlState.whisper.error}</div>
              {/if}
            </div>
            <div class="install-card-action">
              {#if dlState.whisper.active}
                <div class="install-progress-wrap">
                  <div class="install-progress-bar">
                    <div class="install-progress-fill" style="width:{dlState.whisper.percent}%"></div>
                  </div>
                  <span class="install-percent">{dlState.whisper.percent.toFixed(0)}%</span>
                </div>
              {:else if dlState.whisper.done && !dlState.whisper.error}
                <span class="install-done-badge">✓ Done</span>
              {:else}
                <button class="pill-btn pill-primary small" onclick={installWhisper}>
                  Install
                </button>
              {/if}
            </div>
          </div>

          <!-- llama.cpp card -->
          <div class="install-card">
            <div class="install-card-icon llama-icon">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/>
              </svg>
            </div>
            <div class="install-card-info">
              <div class="install-card-name">llama.cpp</div>
              <div class="install-card-desc">LLM inference engine • macOS • Linux • Windows</div>
              {#if dlState.llama.done && !dlState.llama.error && dlState.llama.path}
                <div class="install-path">{dlState.llama.path}</div>
              {/if}
              {#if dlState.llama.error}
                <div class="install-error">{dlState.llama.error}</div>
              {/if}
            </div>
            <div class="install-card-action">
              {#if dlState.llama.active}
                <div class="install-progress-wrap">
                  <div class="install-progress-bar">
                    <div class="install-progress-fill" style="width:{dlState.llama.percent}%"></div>
                  </div>
                  <span class="install-percent">{dlState.llama.percent.toFixed(0)}%</span>
                </div>
              {:else if dlState.llama.done && !dlState.llama.error}
                <span class="install-done-badge">✓ Done</span>
              {:else}
                <button class="pill-btn pill-primary small" onclick={installLlama}>
                  Install
                </button>
              {/if}
            </div>
          </div>

          <div class="platform-note">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" style="opacity:.5;flex-shrink:0;margin-top:1px">
              <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-6h2v6zm0-8h-2V7h2v2z"/>
            </svg>
            iOS &amp; Android: build from source or use platform SDK. See
            <a href="https://github.com/ggerganov/whisper.cpp" target="_blank">whisper.cpp</a> /
            <a href="https://github.com/ggerganov/llama.cpp" target="_blank">llama.cpp</a>.
          </div>
        </div>

        <!-- Models section -->
        <div class="install-section-label" style="margin-top:18px">AI Models</div>
        <div class="model-list">
          {#each MODEL_CATALOG as model}
            <div class="model-row">
              <div class="model-badge badge-{model.badge.toLowerCase()}">{model.badge}</div>
              <div class="model-info">
                <div class="model-name">{model.label}
                  {#if dlState[model.id]?.done && !dlState[model.id]?.error && dlState[model.id]?.file_size}
                    <span class="model-size model-size-actual">{formatBytes(dlState[model.id].file_size!)}</span>
                  {:else}
                    <span class="model-size">{model.size}</span>
                  {/if}
                </div>
                <div class="model-desc">{model.desc}</div>
                {#if dlState[model.id]?.done && !dlState[model.id]?.error && dlState[model.id]?.path}
                  <div class="install-path">{dlState[model.id].path}</div>
                {/if}
                {#if dlState[model.id]?.error}
                  <div class="install-error">{dlState[model.id].error}</div>
                {/if}
              </div>
              <div class="model-action">
                {#if dlState[model.id]?.active}
                  <div class="install-progress-wrap" style="width:100px">
                    <div class="install-progress-bar">
                      <div class="install-progress-fill" style="width:{dlState[model.id].percent}%"></div>
                    </div>
                    <span class="install-percent">{(dlState[model.id].percent ?? 0).toFixed(0)}%</span>
                  </div>
                {:else if dlState[model.id]?.done && !dlState[model.id]?.error}
                  <div class="model-done-actions">
                    <span class="install-done-badge">✓ Downloaded</span>
                    <button
                      class="pill-btn pill-danger small"
                      title="Delete model file"
                      onclick={() => deleteModel(model)}
                    >
                      Delete
                    </button>
                  </div>
                {:else}
                  <button
                    class="pill-btn pill-ghost small"
                    onclick={() => downloadModel(model)}
                  >
                    Download
                  </button>
                {/if}
              </div>
            </div>
          {/each}
        </div>
      </div>

    <!-- ── Config tab ── -->
    {:else}
      <div class="modal-body">
        <fieldset class="settings-group">
          <legend>Whisper.cpp</legend>
          <label>
            <span>Executable path</span>
            <input
              bind:value={config.whisper_path}
              placeholder="e.g. /usr/local/bin/whisper-cli"
              spellcheck="false"
            />
          </label>
          <label>
            <span>Model path (.bin)</span>
            <input
              bind:value={config.whisper_model}
              placeholder="e.g. /models/ggml-small.bin"
              spellcheck="false"
            />
          </label>
        </fieldset>

        <fieldset class="settings-group">
          <legend>llama.cpp</legend>
          <label>
            <span>Executable path</span>
            <input
              bind:value={config.llama_path}
              placeholder="e.g. /usr/local/bin/llama-cli"
              spellcheck="false"
            />
          </label>
          <label>
            <span>Model path (.gguf)</span>
            <input
              bind:value={config.llama_model}
              placeholder="e.g. /models/llama-3.2-3b-q4_k_m.gguf"
              spellcheck="false"
            />
          </label>
        </fieldset>

        <div class="settings-hint">
          Use the <strong>Install</strong> tab to auto-download engines &amp; models.
          Paths are filled automatically after installation.
        </div>
      </div>
    {/if}

    <div class="modal-footer">
      <button class="pill-btn pill-ghost" onclick={() => (showSettings = false)}>
        Close
      </button>
      {#if settingsTab === 'config'}
        <button class="pill-btn pill-primary" onclick={saveSettings}>
          Save
        </button>
      {/if}
    </div>
  </div>
{/if}

<!-- =========================================================================
     STYLES
     ========================================================================= -->

<style>
  /* ── Reset & root variables ── */
  :global(*) {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }

  :global(body) {
    font-family: "Inter", system-ui, -apple-system, sans-serif;
    background: #08080f;
    color: #e2e2f0;
    height: 100vh;
    overflow: hidden;
  }

  :root {
    --glass: rgba(255, 255, 255, 0.055);
    --glass-border: rgba(255, 255, 255, 0.1);
    --glass-hover: rgba(255, 255, 255, 0.09);
    --text: #e2e2f0;
    --text-muted: #89a6bf;
    --accent: #127fc6;
    --accent2: #1ab5df;
    --accent-rgb: 18, 127, 198;
    --accent2-rgb: 26, 181, 223;
    --recording: #f87171;
    --radius: 16px;
    --radius-sm: 10px;
  }

  /* ── App shell ── */
  .app {
    position: relative;
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }

  /* ── Animated gradient background ── */
  .bg-mesh {
    position: fixed;
    inset: 0;
    z-index: 0;
    background:
      radial-gradient(ellipse 82% 62% at 8% 8%, rgba(18, 127, 198, 0.2) 0%, transparent 62%),
      radial-gradient(ellipse 70% 52% at 92% 92%, rgba(26, 181, 223, 0.16) 0%, transparent 56%),
      radial-gradient(ellipse 68% 86% at 50% 52%, rgba(5, 19, 35, 0.96) 0%, #060d18 100%);
    pointer-events: none;
  }

  /* ── Glass mixin ── */
  .glass,
  .glass-card {
    position: relative;
    z-index: 1;
    background: var(--glass);
    backdrop-filter: blur(24px) saturate(160%);
    -webkit-backdrop-filter: blur(24px) saturate(160%);
    border: 1px solid var(--glass-border);
  }

  /* ── Header ── */
  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 20px;
    height: 56px;
    border-radius: 0;
    border-top: none;
    border-left: none;
    border-right: none;
    flex-shrink: 0;
  }

  .header-left {
    display: flex;
    align-items: center;
    gap: 16px;
    min-width: 0;
  }

  .header-right {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-shrink: 0;
  }

  .logo {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.3px;
    white-space: nowrap;
    background: linear-gradient(135deg, #8fd6ef, #1ab5df);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }

  .logo svg {
    flex-shrink: 0;
  }

  .logo-mark {
    filter: drop-shadow(0 4px 12px rgba(18, 127, 198, 0.25));
  }

  .title-input {
    background: transparent;
    border: none;
    outline: none;
    font-family: inherit;
    font-size: 14px;
    font-weight: 500;
    color: var(--text);
    min-width: 0;
    max-width: 300px;
    padding: 4px 8px;
    border-radius: 6px;
    transition: background 0.15s;
  }

  .title-input:focus {
    background: rgba(255, 255, 255, 0.06);
  }

  .title-input::placeholder {
    color: var(--text-muted);
  }

  /* ── Status pill ── */
  .status-pill {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 20px;
    white-space: nowrap;
    border: 1px solid transparent;
    animation: fadeIn 0.2s ease;
  }

  .status-info {
    background: rgba(96, 165, 250, 0.12);
    border-color: rgba(96, 165, 250, 0.25);
    color: #93c5fd;
  }

  .status-success {
    background: rgba(74, 222, 128, 0.12);
    border-color: rgba(74, 222, 128, 0.25);
    color: #86efac;
  }

  .status-error {
    background: rgba(248, 113, 113, 0.12);
    border-color: rgba(248, 113, 113, 0.25);
    color: #fca5a5;
  }

  .status-processing {
    background: rgba(var(--accent2-rgb), 0.14);
    border-color: rgba(var(--accent2-rgb), 0.35);
    color: #8fd6ef;
  }

  /* ── Icon button ── */
  .icon-btn {
    background: transparent;
    border: none;
    color: var(--text-muted);
    cursor: pointer;
    padding: 6px;
    border-radius: var(--radius-sm);
    display: flex;
    align-items: center;
    justify-content: center;
    transition: color 0.15s, background 0.15s;
  }

  .icon-btn:hover {
    color: var(--text);
    background: var(--glass-hover);
  }

  .icon-btn.small {
    padding: 4px;
  }

  /* ── Main grid ── */
  .main-grid {
    display: grid;
    grid-template-columns: 1fr 380px;
    gap: 14px;
    padding: 14px;
    flex: 1;
    min-height: 0;
    position: relative;
    z-index: 1;
  }

  .left-col {
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-height: 0;
  }

  /* ── Glass cards ── */
  .glass-card {
    border-radius: var(--radius);
    overflow: hidden;
  }

  /* ── Recording panel ── */
  .recording-panel {
    padding: 18px 20px;
    flex-shrink: 0;
  }

  .rec-row {
    display: flex;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
  }

  /* ── Mic button ── */
  .mic-btn {
    width: 64px;
    height: 64px;
    border-radius: 50%;
    border: none;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    color: white;
    transition: transform 0.15s, box-shadow 0.2s;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    box-shadow: 0 0 0 0 rgba(var(--accent-rgb), 0);
  }

  .mic-btn:hover {
    transform: scale(1.05);
    box-shadow: 0 0 20px rgba(var(--accent-rgb), 0.45);
  }

  .mic-btn.recording {
    background: linear-gradient(135deg, #f87171, #fb923c);
    animation: pulse-ring 1.4s ease-in-out infinite;
  }

  @keyframes pulse-ring {
    0% {
      box-shadow: 0 0 0 0 rgba(248, 113, 113, 0.5);
    }
    70% {
      box-shadow: 0 0 0 14px rgba(248, 113, 113, 0);
    }
    100% {
      box-shadow: 0 0 0 0 rgba(248, 113, 113, 0);
    }
  }

  .rec-info {
    display: flex;
    flex-direction: column;
    gap: 4px;
    flex: 1;
    min-width: 0;
  }

  .rec-timer {
    font-size: 13px;
    font-weight: 600;
    color: var(--text-muted);
    letter-spacing: 1px;
    display: flex;
    align-items: center;
    gap: 6px;
    font-variant-numeric: tabular-nums;
  }

  .rec-timer.active {
    color: var(--recording);
  }

  .rec-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--recording);
    animation: blink 1s ease-in-out infinite;
  }

  @keyframes blink {
    0%,
    100% {
      opacity: 1;
    }
    50% {
      opacity: 0.2;
    }
  }

  .waveform {
    width: 100%;
    max-width: 360px;
    height: 52px;
    display: block;
  }

  .rec-actions {
    display: flex;
    gap: 8px;
    flex-shrink: 0;
  }

  /* ── Pill buttons ── */
  .pill-btn {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 7px 16px;
    border-radius: 20px;
    border: none;
    cursor: pointer;
    font-family: inherit;
    font-size: 13px;
    font-weight: 500;
    transition: all 0.15s;
    white-space: nowrap;
  }

  .pill-btn.small {
    padding: 5px 12px;
    font-size: 12px;
  }

  .pill-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .pill-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: white;
    box-shadow: 0 2px 12px rgba(var(--accent-rgb), 0.3);
  }

  .pill-primary:not(:disabled):hover {
    box-shadow: 0 4px 20px rgba(var(--accent-rgb), 0.5);
    transform: translateY(-1px);
  }

  .pill-ghost {
    background: var(--glass);
    border: 1px solid var(--glass-border);
    color: var(--text-muted);
  }

  .pill-ghost:not(:disabled):hover {
    background: var(--glass-hover);
    color: var(--text);
  }

  .pill-danger {
    background: rgba(239, 68, 68, 0.12);
    border: 1px solid rgba(239, 68, 68, 0.3);
    color: #f87171;
  }

  .pill-danger:not(:disabled):hover {
    background: rgba(239, 68, 68, 0.22);
    color: #fca5a5;
  }

  .model-done-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    justify-content: flex-end;
  }

  .model-size-actual {
    color: #9de6ff;
    font-weight: 600;
  }

  /* ── Panel header ── */
  .panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 18px 10px;
    border-bottom: 1px solid var(--glass-border);
  }

  .panel-title {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--text-muted);
  }

  .panel-actions {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .export-menu-wrap {
    position: relative;
  }

  .export-menu {
    position: absolute;
    top: calc(100% + 8px);
    right: 0;
    min-width: 190px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 6px;
    border-radius: 10px;
    background: rgba(18, 18, 28, 0.95);
    border: 1px solid var(--glass-border);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
    z-index: 40;
  }

  .export-menu-item {
    border: none;
    border-radius: 8px;
    background: transparent;
    color: var(--text);
    text-align: left;
    padding: 8px 10px;
    font-size: 12.5px;
    font-family: inherit;
    cursor: pointer;
  }

  .export-menu-item:hover {
    background: var(--glass-hover);
  }

  /* ── Transcript panel ── */
  .transcript-panel {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
  }

  .transcript-body {
    flex: 1;
    overflow-y: auto;
    padding: 16px 18px;
    scrollbar-width: thin;
    scrollbar-color: rgba(255, 255, 255, 0.12) transparent;
  }

  .transcript-text {
    font-size: 14.5px;
    line-height: 1.75;
    color: var(--text);
    white-space: pre-wrap;
    word-break: break-word;
  }

  .inline-editor {
    width: 100%;
    min-height: 220px;
    resize: vertical;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--glass-border);
    border-radius: 10px;
    padding: 12px;
    color: var(--text);
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 13px;
    line-height: 1.65;
    outline: none;
  }

  .inline-editor:focus {
    border-color: rgba(var(--accent-rgb), 0.65);
    box-shadow: 0 0 0 2px rgba(var(--accent-rgb), 0.18);
  }

  .markdown-view {
    color: var(--text);
    font-size: 13.5px;
    line-height: 1.7;
    word-break: break-word;
  }

  :global(.markdown-view h1),
  :global(.markdown-view h2),
  :global(.markdown-view h3),
  :global(.markdown-view h4),
  :global(.markdown-view h5),
  :global(.markdown-view h6) {
    margin: 10px 0 8px;
    font-weight: 700;
    line-height: 1.35;
  }

  :global(.markdown-view h1) { font-size: 20px; }
  :global(.markdown-view h2) { font-size: 17px; }
  :global(.markdown-view h3) { font-size: 15px; }

  :global(.markdown-view p) {
    margin: 0 0 10px;
  }

  :global(.markdown-view ul),
  :global(.markdown-view ol) {
    margin: 0 0 12px 20px;
    padding: 0;
  }

  :global(.markdown-view li) {
    margin: 3px 0;
  }

  :global(.markdown-view code) {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12px;
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 5px;
    padding: 1px 5px;
  }

  :global(.markdown-view pre) {
    margin: 10px 0;
    background: rgba(0, 0, 0, 0.3);
    border: 1px solid var(--glass-border);
    border-radius: 10px;
    padding: 12px;
    overflow-x: auto;
  }

  :global(.markdown-view pre code) {
    background: transparent;
    border: none;
    padding: 0;
  }

  :global(.markdown-view a) {
    color: #93c5fd;
    text-decoration: none;
  }

  :global(.markdown-view a:hover) {
    text-decoration: underline;
  }

  /* ── Empty state ── */
  .empty-state {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 8px;
    padding: 20px 0;
    color: var(--text-muted);
    font-size: 13.5px;
    line-height: 1.6;
  }

  .empty-state.centered {
    align-items: center;
    text-align: center;
    padding: 40px 20px;
    flex: 1;
    justify-content: center;
  }

  /* ── AI panel ── */
  .ai-panel {
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }

  .ai-tabs {
    display: flex;
    gap: 2px;
    padding: 8px 12px;
    border-bottom: 1px solid var(--glass-border);
    flex-shrink: 0;
  }

  .tab-btn {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    padding: 7px 6px;
    border: none;
    border-radius: var(--radius-sm);
    background: transparent;
    color: var(--text-muted);
    font-family: inherit;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s;
    white-space: nowrap;
  }

  .tab-btn:hover {
    background: var(--glass-hover);
    color: var(--text);
  }

  .tab-btn.active {
    background: rgba(var(--accent-rgb), 0.2);
    color: #9de6ff;
    border: 1px solid rgba(var(--accent2-rgb), 0.4);
  }

  .tab-icon {
    font-size: 11px;
    opacity: 0.75;
  }

  .ai-content {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }

  .ai-result-wrapper {
    flex: 1;
    overflow-y: auto;
    padding: 14px 16px;
    scrollbar-width: thin;
    scrollbar-color: rgba(255, 255, 255, 0.12) transparent;
  }

  .ai-result {
    font-family: inherit;
    font-size: 13.5px;
    line-height: 1.7;
    color: var(--text);
    white-space: normal;
    word-break: break-word;
  }

  .ai-footer {
    display: flex;
    gap: 8px;
    padding: 10px 14px;
    border-top: 1px solid var(--glass-border);
    flex-shrink: 0;
  }

  .ai-loading {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 14px;
    color: var(--text-muted);
    font-size: 13px;
  }

  /* ── Loading dots ── */
  .loading-dots {
    display: flex;
    gap: 6px;
  }

  .loading-dots span {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    animation: bounce 1.2s ease-in-out infinite;
  }

  .loading-dots span:nth-child(2) {
    animation-delay: 0.2s;
  }

  .loading-dots span:nth-child(3) {
    animation-delay: 0.4s;
  }

  @keyframes bounce {
    0%,
    80%,
    100% {
      transform: scale(0.6);
      opacity: 0.4;
    }
    40% {
      transform: scale(1);
      opacity: 1;
    }
  }

  /* ── Spinner ── */
  .spinner {
    display: inline-block;
    width: 12px;
    height: 12px;
    border: 2px solid rgba(255, 255, 255, 0.2);
    border-top-color: currentColor;
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    flex-shrink: 0;
  }

  .spinner.small {
    width: 9px;
    height: 9px;
    border-width: 1.5px;
  }

  @keyframes spin {
    to {
      transform: rotate(360deg);
    }
  }

  /* ── Settings modal ── */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(0, 0, 0, 0.55);
    backdrop-filter: blur(4px);
    animation: fadeIn 0.15s ease;
  }

  .modal {
    position: fixed;
    top: 50%;
    left: 50%;
    z-index: 101;
    transform: translate(-50%, -50%);
    width: 480px;
    max-width: calc(100vw - 40px);
    border-radius: var(--radius);
    animation: slideUp 0.2s ease;
    overflow: hidden;
  }

  .modal-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 20px 14px;
    border-bottom: 1px solid var(--glass-border);
  }

  .modal-header h2 {
    font-size: 15px;
    font-weight: 600;
  }

  .modal-body {
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  .settings-group {
    border: 1px solid var(--glass-border);
    border-radius: var(--radius-sm);
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .settings-group legend {
    padding: 0 6px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--text-muted);
  }

  .settings-group label {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .settings-group label span {
    font-size: 12px;
    color: var(--text-muted);
  }

  .settings-group input {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--glass-border);
    border-radius: 8px;
    padding: 8px 12px;
    color: var(--text);
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12.5px;
    outline: none;
    transition: border-color 0.15s;
    width: 100%;
  }

  .settings-group input:focus {
    border-color: var(--accent);
  }

  .settings-group input::placeholder {
    color: rgba(132, 132, 168, 0.5);
  }

  .settings-hint {
    font-size: 12px;
    color: var(--text-muted);
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--glass-border);
    border-radius: 8px;
    padding: 10px 14px;
    line-height: 1.6;
  }

  .settings-hint code {
    background: rgba(139, 124, 248, 0.15);
    color: #c4b5fd;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 11.5px;
  }

  .modal-footer {
    display: flex;
    justify-content: flex-end;
    gap: 10px;
    padding: 14px 20px;
    border-top: 1px solid var(--glass-border);
  }

  /* ── Animations ── */
  @keyframes fadeIn {
    from {
      opacity: 0;
    }
    to {
      opacity: 1;
    }
  }

  @keyframes slideUp {
    from {
      opacity: 0;
      transform: translate(-50%, -46%);
    }
    to {
      opacity: 1;
      transform: translate(-50%, -50%);
    }
  }

  /* ── Scrollbar ── */
  :global(::-webkit-scrollbar) {
    width: 5px;
  }

  :global(::-webkit-scrollbar-track) {
    background: transparent;
  }

  :global(::-webkit-scrollbar-thumb) {
    background: rgba(255, 255, 255, 0.12);
    border-radius: 3px;
  }

  :global(::-webkit-scrollbar-thumb:hover) {
    background: rgba(255, 255, 255, 0.22);
  }

  /* ── Settings tabs ── */
  .settings-tabs {
    display: flex;
    gap: 4px;
    padding: 0 20px 2px;
    border-bottom: 1px solid var(--glass-border);
  }

  .stab {
    background: none;
    border: none;
    color: var(--text-muted);
    font-size: 13px;
    font-weight: 500;
    padding: 8px 14px;
    cursor: pointer;
    border-bottom: 2px solid transparent;
    transition: color 0.15s, border-color 0.15s;
    margin-bottom: -1px;
  }

  .stab:hover {
    color: var(--text-primary);
  }

  .stab.active {
    color: var(--accent);
    border-bottom-color: var(--accent);
  }

  /* ── Install tab ── */
  .install-tab {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .install-section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    padding: 0 2px 4px;
  }

  .install-cards {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .install-card {
    display: flex;
    align-items: center;
    gap: 12px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--glass-border);
    border-radius: 12px;
    padding: 12px 14px;
  }

  .install-card-icon {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }

  .whisper-icon {
    background: linear-gradient(135deg, rgba(var(--accent-rgb), 0.34), rgba(var(--accent2-rgb), 0.2));
    color: #93e0f8;
  }

  .llama-icon {
    background: linear-gradient(135deg, rgba(var(--accent2-rgb), 0.32), rgba(13, 93, 152, 0.18));
    color: #a7ecff;
  }

  .install-card-info {
    flex: 1;
    min-width: 0;
  }

  .install-card-name {
    font-size: 13px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .install-card-desc {
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 1px;
  }

  .install-card-action {
    flex-shrink: 0;
    display: flex;
    align-items: center;
  }

  .install-path {
    font-size: 10.5px;
    color: #9adff2;
    margin-top: 3px;
    word-break: break-all;
    opacity: 0.85;
  }

  .install-error {
    font-size: 10.5px;
    color: #f87171;
    margin-top: 3px;
  }

  .install-progress-wrap {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-direction: column;
    width: 90px;
  }

  .install-progress-bar {
    width: 100%;
    height: 5px;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 3px;
    overflow: hidden;
  }

  .install-progress-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    border-radius: 3px;
    transition: width 0.3s ease;
  }

  .install-percent {
    font-size: 10px;
    color: var(--text-muted);
    white-space: nowrap;
  }

  .install-done-badge {
    font-size: 12px;
    font-weight: 600;
    color: #9de6ff;
    padding: 3px 10px;
    background: rgba(var(--accent2-rgb), 0.16);
    border-radius: 99px;
    border: 1px solid rgba(var(--accent2-rgb), 0.3);
  }

  .platform-note {
    display: flex;
    gap: 6px;
    align-items: flex-start;
    font-size: 11px;
    color: var(--text-muted);
    line-height: 1.55;
    padding: 8px 10px;
    background: rgba(255, 255, 255, 0.02);
    border-radius: 8px;
    border: 1px solid var(--glass-border);
  }

  .platform-note a {
    color: var(--accent);
    text-decoration: none;
  }

  .platform-note a:hover {
    text-decoration: underline;
  }

  /* ── Model list ── */
  .model-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .model-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--glass-border);
    border-radius: 10px;
    transition: background 0.15s;
  }

  .model-row:hover {
    background: rgba(255, 255, 255, 0.055);
  }

  .model-badge {
    flex-shrink: 0;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 3px 8px;
    border-radius: 6px;
    width: 52px;
    text-align: center;
  }

  .badge-whisper {
    background: rgba(var(--accent-rgb), 0.2);
    color: #9de6ff;
    border: 1px solid rgba(var(--accent-rgb), 0.35);
  }

  .badge-llm {
    background: rgba(var(--accent2-rgb), 0.18);
    color: #9de6ff;
    border: 1px solid rgba(var(--accent2-rgb), 0.3);
  }

  .model-info {
    flex: 1;
    min-width: 0;
  }

  .model-name {
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text-primary);
    display: flex;
    align-items: baseline;
    gap: 6px;
  }

  .model-size {
    font-size: 10.5px;
    font-weight: 400;
    color: var(--text-muted);
  }

  .model-desc {
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 1px;
  }

  .model-action {
    flex-shrink: 0;
    display: flex;
    align-items: center;
  }

  .pill-btn.small {
    font-size: 11.5px;
    padding: 5px 12px;
  }
</style>
