/** WebGPU (GPU-resident KV cache) / WASM ONNX inference runner backed by unified Blood WASM core.
 *
 * Designed to execute inside a dedicated Web Worker (`worker.ts`) with zero DOM/AudioContext dependency.
 */

import * as ort from "onnxruntime-web/webgpu";
import {
  AUDIO_SPEC_DIM,
  computeStereoHpssSpec,
  detectAudioRedlines,
  parseReferenceFile,
  sampleSpec3TapFloat,
  type Redline,
  type TimingTableEntry,
} from "./audioSpec.ts";
import { loadMappuCore, type BeatmapRating } from "./mappuCore.ts";
import {
  ANGLE_VOCAB,
  CHORD_RATIO_VOCAB,
  C_PERP_ZERO_BIN,
  CURSOR_STATE_DIM,
  DELTA_EOS,
  DELTA_MAX_GAP,
  DELTA_SKIP_48,
  DELTA_VOCAB,
  DIST_VOCAB,
  GRID_COND_DIM,
  LOOKAHEAD_OFFSETS,
  MIN_SLIDER_SCALE_PX,
  NUM_LOOKAHEAD,
  OBJ_CIRCLE,
  OBJ_SLIDER,
  OBJ_SPINNER,
  PLAYFIELD_H,
  PLAYFIELD_W,
  PREV_BOS,
  PREV_CIRCLE,
  PREV_SKIP,
  PREV_SLIDER,
  PREV_SPINNER,
  REPEAT_VOCAB,
  SLIDER_EXIT_VOCAB,
  SLOTS_PER_BEAT,
  SPAN_VOCAB,
  SV_DEFAULT_BIN,
  SV_TABLE,
  autoDifficultyParams,
  buildBeatGridFromRedlines,
  buildGlobalCond,
  buildOszBytes,
  decodeToOsu,
  dequantizeAngle,
  dequantizeDist,
  wrapAngle,
  type GeneratedEvent,
} from "./schema.ts";
import { encodeTagNames, hashMapperId, TAG_DIM } from "./tags.ts";

export type ModelPrecision = "int8" | "fp16";

export interface GenerateParams {
  readonly precision: ModelPrecision;
  readonly targetSr: number;
  readonly circleSize: number;
  readonly candidates: number;
  readonly cfgScale: number;
  readonly temperature: number;
  readonly topP: number;
  readonly posTags: readonly string[];
  readonly negTags: readonly string[];
  readonly mapperUserId: string;
  readonly manualBpm: number | null;
  readonly manualOffsetMs: number | null;
  readonly titleOverride: string;
  readonly artistOverride: string;
  readonly seed: number;
}

export interface WorkerGenerateInput extends GenerateParams {
  readonly left: Float32Array;
  readonly right: Float32Array;
  readonly sampleRate: number;
  readonly durationMs: number;
  readonly audioBytes: Uint8Array;
  readonly audioFileName: string;
  readonly refBytes?: Uint8Array | null;
  readonly refFileName?: string | null;
  readonly wasmUrl?: string;
}

export interface ProgressUpdate {
  readonly stage: "model" | "audio" | "encode" | "sample" | "score";
  readonly label: string;
  readonly fraction: number;
  readonly backend?: string;
}

export interface GenerationResult {
  readonly osuText: string;
  readonly oszBytes: Uint8Array;
  readonly oszFilename: string;
  readonly osuFilename: string;
  readonly audioFilename: string;
  readonly title: string;
  readonly artist: string;
  readonly version: string;
  readonly durationMs: number;
  readonly redlines: readonly Redline[];
  readonly events: readonly GeneratedEvent[];
  readonly rating: BeatmapRating;
  readonly bestCandidate: number;
  readonly totalCandidates: number;
  readonly elapsedSec: number;
  readonly backend: string;
  readonly circleSize: number;
  readonly approachRate: number;
}

const HF_BASE = "https://huggingface.co/drobson03/mappu/resolve/main/onnx";
const CACHE_NAME = "mappu-onnx-v2";
const ENC_WINDOW = 96;
const D_MODEL = 512;
const N_HEADS = 8;
const HEAD_DIM = 64;
const N_LAYERS = 12;

interface LoadedSessions {
  readonly precision: ModelPrecision;
  readonly backend: string;
  readonly gpuKv: boolean;
  readonly encoder: ort.InferenceSession;
  readonly cond: ort.InferenceSession;
  readonly outer: ort.InferenceSession;
  readonly micro: ort.InferenceSession;
}

let cachedSessions: LoadedSessions | null = null;

function safeDispose(tensor: ort.Tensor | null | undefined): void {
  if (!tensor) return;
  try {
    if (tensor.location === "gpu-buffer" && typeof tensor.dispose === "function") {
      tensor.dispose();
    }
  } catch {
    // Ignore double-dispose
  }
}

function makeRng(seed: number): () => number {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function fetchCachedBytes(
  url: string,
  onBytes: (loaded: number, total: number) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        onBytes(buf.byteLength, buf.byteLength);
        return buf;
      }
    } catch {
      // Cache API unavailable
    }
  }

  const resp = await fetch(url, signal ? { signal } : undefined);
  if (!resp.ok) throw new Error(`Failed to download ${url} (HTTP ${resp.status})`);
  const total = Number(resp.headers.get("content-length") || 0);

  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onBytes(buf.byteLength, buf.byteLength);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onBytes(loaded, total || loaded);
    }
  }

  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        url,
        new Response(merged, {
          headers: { "content-type": "application/octet-stream", "content-length": String(merged.byteLength) },
        }),
      );
    } catch {
      // Ignore quota errors
    }
  }
  return merged;
}

export async function detectWebGpuSupport(): Promise<{ available: boolean; reason: string }> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { available: false, reason: "navigator.gpu unavailable in Worker" };
  }
  try {
    const gpu = (
      navigator as unknown as {
        gpu: { requestAdapter: (opts?: { powerPreference?: string }) => Promise<unknown | null> };
      }
    ).gpu;
    const adapter = (await gpu.requestAdapter({ powerPreference: "high-performance" })) ?? (await gpu.requestAdapter());
    return adapter
      ? { available: true, reason: "ok" }
      : { available: false, reason: "gpu.requestAdapter() returned null" };
  } catch (err) {
    return { available: false, reason: err instanceof Error ? err.message : String(err) };
  }
}

async function createSessionsWithGpuKv(
  buffers: readonly Uint8Array[],
  hasWebGpu: boolean,
  onProgress: (p: ProgressUpdate) => void,
): Promise<Omit<LoadedSessions, "precision">> {
  const names = ["encoder", "cond", "outer_step", "micro_step"] as const;
  let gpuKvErr = "";
  let gpuErr = "";

  if (hasWebGpu) {
    // 1. Try WebGPU with GPU-resident KV cache & cross-attention (create sequentially to avoid JSEP init race)
    const gpuKvLocs: ReadonlyArray<NonNullable<ort.InferenceSession.SessionOptions["preferredOutputLocation"]>> = [
      { h_fine: "cpu", h_fine_down: "cpu", beat_mask: "gpu-buffer", cross_k: "gpu-buffer", cross_v: "gpu-buffer" },
      { ada_params: "gpu-buffer" },
      { delta_logits: "cpu", s0: "gpu-buffer", present_k: "gpu-buffer", present_v: "gpu-buffer" },
      {
        seq_out: "gpu-buffer",
        type_nc: "cpu", span: "cpu", repeat: "cpu", sv: "cpu", dist: "cpu", dist_res: "cpu",
        angle: "cpu", angle_res: "cpu", exit_ang: "cpu", chord_ratio: "cpu",
        c1_along: "cpu", c1_perp: "cpu", c2_along: "cpu", c2_perp: "cpu",
      },
    ];
    try {
      const built: ort.InferenceSession[] = [];
      for (let i = 0; i < buffers.length; i++) {
        onProgress({
          stage: "model",
          label: `Compiling ${names[i]}.onnx for WebGPU (GPU-KV)...`,
          fraction: 0.18 + i * 0.006,
          backend: "WebGPU (GPU-KV)",
        });
        built.push(
          await ort.InferenceSession.create(buffers[i], {
            executionProviders: ["webgpu"],
            preferredOutputLocation: gpuKvLocs[i],
          }),
        );
      }
      return { backend: "WebGPU (GPU-KV)", gpuKv: true, encoder: built[0], cond: built[1], outer: built[2], micro: built[3] };
    } catch (err) {
      gpuKvErr = err instanceof Error ? err.message : String(err);
      console.warn("[Mappu] WebGPU GPU-KV init failed, trying standard WebGPU:", gpuKvErr);
    }

    // 2. Fallback to standard WebGPU (CPU-mirrored outputs)
    try {
      const built: ort.InferenceSession[] = [];
      for (let i = 0; i < buffers.length; i++) {
        onProgress({
          stage: "model",
          label: `Compiling ${names[i]}.onnx for WebGPU...`,
          fraction: 0.18 + i * 0.006,
          backend: "WebGPU",
        });
        built.push(await ort.InferenceSession.create(buffers[i], { executionProviders: ["webgpu"] }));
      }
      return { backend: "WebGPU", gpuKv: false, encoder: built[0], cond: built[1], outer: built[2], micro: built[3] };
    } catch (err) {
      gpuErr = err instanceof Error ? err.message : String(err);
      console.warn("[Mappu] Standard WebGPU init failed, falling back to WASM CPU:", gpuErr);
    }
  }

  // 3. Fallback to WASM CPU
  const built: ort.InferenceSession[] = [];
  for (let i = 0; i < buffers.length; i++) {
    built.push(await ort.InferenceSession.create(buffers[i], { executionProviders: ["wasm"] }));
  }
  const detail = gpuErr ? `WASM CPU (WebGPU err: ${gpuErr.slice(0, 60)})` : "WASM CPU";
  return { backend: detail, gpuKv: false, encoder: built[0], cond: built[1], outer: built[2], micro: built[3] };
}

async function ensureSessions(
  precision: ModelPrecision,
  onProgress: (p: ProgressUpdate) => void,
  signal?: AbortSignal,
): Promise<LoadedSessions> {
  if (cachedSessions && cachedSessions.precision === precision) {
    onProgress({
      stage: "model",
      label: `Loaded cached ${precision.toUpperCase()} model (${cachedSessions.backend})`,
      fraction: 0.2,
      backend: cachedSessions.backend,
    });
    return cachedSessions;
  }

  const gpuCheck = await detectWebGpuSupport();
  const hasWebGpu = gpuCheck.available;
  if (!hasWebGpu) {
    console.warn("[Mappu] WebGPU unavailable in Worker:", gpuCheck.reason);
  }
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  if (typeof self !== "undefined" && !self.crossOriginIsolated) {
    ort.env.wasm.numThreads = 1;
  }
  const initialLabel = hasWebGpu ? "WebGPU" : `WASM CPU (${gpuCheck.reason})`;

  const files = ["encoder.onnx", "cond.onnx", "outer_step.onnx", "micro_step.onnx"] as const;
  const loadedBytes = [0, 0, 0, 0];
  const totalBytes =
    precision === "int8" ? [39.8e6, 31.5e6, 54.8e6, 5.8e6] : [78.4e6, 62.1e6, 108.2e6, 11.4e6];

  const reportDownload = (fileIdx: number) => {
    const sumLoaded = loadedBytes.reduce((a, b) => a + b, 0);
    const sumTotal = totalBytes.reduce((a, b) => a + b, 0);
    const pct = Math.min(1, sumLoaded / Math.max(1, sumTotal));
    onProgress({
      stage: "model",
      label: `Downloading ${files[fileIdx]} (${(sumLoaded / 1e6).toFixed(1)} / ${(sumTotal / 1e6).toFixed(0)} MB)`,
      fraction: 0.02 + 0.16 * pct,
      backend: initialLabel,
    });
  };

  const buffers: Uint8Array[] = [];
  for (let i = 0; i < files.length; i++) {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const url = `${HF_BASE}/${precision}/${files[i]}`;
    const buf = await fetchCachedBytes(
      url,
      (l, t) => {
        loadedBytes[i] = l;
        if (t > 0) totalBytes[i] = t;
        reportDownload(i);
      },
      signal,
    );
    buffers.push(buf);
  }

  onProgress({
    stage: "model",
    label: `Initializing ${initialLabel} ONNX sessions...`,
    fraction: 0.19,
    backend: initialLabel,
  });

  const built = await createSessionsWithGpuKv(buffers, hasWebGpu, onProgress);
  cachedSessions = { precision, ...built };
  return cachedSessions;
}

function applyCfg(logits: Float32Array, vocab: number, K: number, cfgScale: number): Float32Array {
  const out = new Float32Array(K * vocab);
  if (Math.abs(cfgScale - 1.0) <= 1e-4) {
    out.set(logits.subarray(0, K * vocab));
    return out;
  }
  const negOff = K * vocab;
  for (let i = 0; i < K * vocab; i++) {
    const pos = logits[i];
    const neg = logits[negOff + i];
    out[i] = neg + cfgScale * (pos - neg);
  }
  return out;
}

function sampleCategoricalRow(
  logits: Float32Array,
  rowOffset: number,
  vocab: number,
  temperature: number,
  topP: number,
  rng: () => number,
  validMask?: Uint8Array,
  maskOffset = 0,
): number {
  const x = new Float32Array(vocab);
  let anyValid = false;
  if (validMask) {
    for (let i = 0; i < vocab; i++) {
      if (validMask[maskOffset + i]) {
        anyValid = true;
        break;
      }
    }
  }
  let maxV = -1e30;
  let argMax = 0;
  for (let i = 0; i < vocab; i++) {
    const ok = !validMask || !anyValid || validMask[maskOffset + i] !== 0;
    const v = ok ? logits[rowOffset + i] : -1e9;
    x[i] = v;
    if (v > maxV) {
      maxV = v;
      argMax = i;
    }
  }
  if (temperature <= 1e-4) return argMax;

  const invT = 1.0 / temperature;
  const probs = new Float32Array(vocab);
  let sumP = 0;
  for (let i = 0; i < vocab; i++) {
    const e = x[i] <= -1e8 ? 0 : Math.exp((x[i] - maxV) * invT);
    probs[i] = e;
    sumP += e;
  }
  if (!(sumP > 0) || !Number.isFinite(sumP)) return argMax;

  const order = Array.from({ length: vocab }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
  let cum = 0;
  let keepCount = 0;
  for (let idx = 0; idx < vocab; idx++) {
    const p = probs[order[idx]] / sumP;
    cum += p;
    keepCount = idx + 1;
    if (topP > 0 && topP < 1 && cum >= topP) break;
  }

  let keptSum = 0;
  for (let idx = 0; idx < keepCount; idx++) keptSum += probs[order[idx]];
  if (!(keptSum > 0)) return order[0];

  const r = rng() * keptSum;
  let acc = 0;
  for (let idx = 0; idx < keepCount; idx++) {
    acc += probs[order[idx]];
    if (acc >= r) return order[idx];
  }
  return order[keepCount - 1];
}

function parseArtistTitleFromFilename(fileName: string): { artist: string; title: string } {
  const stem = fileName.replace(/\.[^.]+$/, "").trim();
  const sep = stem.indexOf(" - ");
  if (sep > 0) {
    return { artist: stem.slice(0, sep).trim() || "Unknown", title: stem.slice(sep + 3).trim() || "Generated" };
  }
  return { artist: "Unknown", title: stem || "Generated" };
}

function sanitizeFilename(s: string): string {
  return s.replace(/[<>:"/\\|?*]+/g, "_").trim() || "mappu";
}

export async function runBeatmapGeneration(
  input: WorkerGenerateInput,
  onProgress: (p: ProgressUpdate) => void,
  signal?: AbortSignal,
): Promise<GenerationResult> {
  const t0 = performance.now();
  const checkAbort = () => {
    if (signal?.aborted) throw new DOMException("Generation cancelled", "AbortError");
  };

  // 1. Load ONNX sessions + unified Mappu Core WASM in parallel
  const corePromise = loadMappuCore(input.wasmUrl ?? "/mappu_core.wasm");
  const sessions = await ensureSessions(input.precision, onProgress, signal);
  const core = await corePromise;
  checkAbort();

  // 2. Stereo HPSS spectrogram + Stage-0 BPM/phase detection (all off main thread inside Worker)
  onProgress({
    stage: "audio",
    label: "Extracting stereo HPSS spectrogram...",
    fraction: 0.23,
    backend: sessions.backend,
  });
  const { specInt8, nFrames } = computeStereoHpssSpec(input.left, input.right, input.sampleRate);
  checkAbort();

  let redlines: Redline[] = [];
  let allTps: TimingTableEntry[] | undefined;
  let refTitle = "";
  let refArtist = "";

  if (input.refBytes && input.refFileName) {
    const refInfo = parseReferenceFile(input.refFileName, input.refBytes);
    redlines = refInfo.redlines;
    allTps = refInfo.allTps;
    refTitle = refInfo.title;
    refArtist = refInfo.artist;
  }

  if (redlines.length === 0) {
    onProgress({
      stage: "audio",
      label: "Auto-detecting BPM & downbeat phase...",
      fraction: 0.28,
      backend: sessions.backend,
    });
    redlines = detectAudioRedlines(input.left, input.right, input.sampleRate, {
      bpm: input.manualBpm,
      offsetMs: input.manualOffsetMs,
      meter: 4,
    });
  }

  const [r0Off, r0Mpb, r0Meter] = redlines[0];
  const barMs = r0Mpb * Math.max(1, r0Meter);
  if (r0Off > barMs) {
    const nBack = Math.floor(r0Off / barMs);
    redlines = [[r0Off - nBack * barMs, r0Mpb, r0Meter], ...redlines.slice(1)];
  }

  const startMs = Math.max(0.0, redlines[0][0]);
  const endMs = Math.max(startMs + 5000.0, input.durationMs - 500.0);
  const { slotTimeMs, beatPos, gridCond } = buildBeatGridFromRedlines(redlines, startMs, endMs, allTps);
  const rawT = slotTimeMs.length;
  const specGrid = sampleSpec3TapFloat(specInt8, nFrames, input.durationMs, slotTimeMs);

  // Pad T to a multiple of ENC_WINDOW (96 = 8 * SLOTS_PER_BEAT) for exact O(T*W) block-windowed encoder attention
  const T = Math.ceil(rawT / ENC_WINDOW) * ENC_WINDOW;
  const specPad = new Float32Array(T * AUDIO_SPEC_DIM);
  specPad.set(specGrid);
  const gridPad = new Float32Array(T * GRID_COND_DIM);
  gridPad.set(gridCond);
  const bpPad = new Float32Array(T);
  bpPad.set(beatPos);
  if (T > rawT) bpPad.fill(beatPos[rawT - 1] ?? 0, rawT);
  const slotMask = new Uint8Array(T);
  slotMask.fill(1, 0, rawT);

  // 3. Full-song Encoder + AdaLN Conditioning (keep cross-K/V, beat_mask, ada_params GPU-resident!)
  onProgress({
    stage: "encode",
    label: `Encoding song (${(60000 / redlines[0][1]).toFixed(1)} BPM · ${rawT} slots)...`,
    fraction: 0.34,
    backend: sessions.backend,
  });
  checkAbort();

  let encOut: ort.InferenceSession.OnnxValueMapType;
  try {
    encOut = await sessions.encoder.run({
      spec: new ort.Tensor("float32", specPad, [1, T, AUDIO_SPEC_DIM]),
      grid_cond: new ort.Tensor("float32", gridPad, [1, T, GRID_COND_DIM]),
      beat_pos: new ort.Tensor("float32", bpPad, [1, T]),
      slot_mask: new ort.Tensor("bool", slotMask, [1, T]),
    });
  } catch (err) {
    throw new Error(`[encoder T=${T}, ${sessions.backend}] ${err instanceof Error ? err.message : String(err)}`);
  }

  const hFineData = encOut.h_fine.data as Float32Array;
  const hDownData = encOut.h_fine_down.data as Float32Array;
  const beatMaskTensor = encOut.beat_mask;
  const crossKTensor = encOut.cross_k;
  const crossVTensor = encOut.cross_v;

  const autoDiff = autoDifficultyParams(input.targetSr);
  const K = Math.max(1, Math.min(8, Math.round(input.candidates)));
  const useCfg = Math.abs(input.cfgScale - 1.0) > 1e-4;
  const bEff = useCfg ? 2 * K : K;

  const gcSingle = buildGlobalCond({
    targetSr: input.targetSr,
    circleSize: input.circleSize,
    approachRate: autoDiff.approachRate,
    overallDifficulty: autoDiff.overallDifficulty,
    sliderMultiplier: autoDiff.sliderMultiplier,
    year: 2024.0,
  });
  const gcBatch = new Float32Array(bEff * 9);
  for (let b = 0; b < bEff; b++) gcBatch.set(gcSingle, b * 9);

  const mapperBucket = hashMapperId(input.mapperUserId);
  const mapperBatch = new BigInt64Array(bEff);
  for (let k = 0; k < K; k++) mapperBatch[k] = BigInt(mapperBucket);

  const posTv = encodeTagNames(input.posTags);
  const negTv = encodeTagNames(input.negTags);
  const tagBatch = new Float32Array(bEff * TAG_DIM);
  for (let k = 0; k < K; k++) tagBatch.set(posTv, k * TAG_DIM);
  if (useCfg) {
    for (let k = 0; k < K; k++) tagBatch.set(negTv, (K + k) * TAG_DIM);
  }

  let condOut: ort.InferenceSession.OnnxValueMapType;
  try {
    condOut = await sessions.cond.run({
      global_cond: new ort.Tensor("float32", gcBatch, [bEff, 9]),
      mapper_id: new ort.Tensor("int64", mapperBatch, [bEff]),
      tag_vec: new ort.Tensor("float32", tagBatch, [bEff, TAG_DIM]),
    });
  } catch (err) {
    throw new Error(`[cond B=${bEff}, ${sessions.backend}] ${err instanceof Error ? err.message : String(err)}`);
  }
  const adaTensor = condOut.ada_params;

  // 4. Autoregressive KV-cached sampling loop (GPU-resident KV cache + Blood WASM physics/slider core)
  const rng = makeRng(input.seed);
  const maxSteps = Math.min(2400, Math.max(256, Math.round((input.durationMs / 1000.0) * 10)));
  const curSlots = new Int32Array(K);
  const exList = new Float64Array(K).fill(256.0);
  const eyList = new Float64Array(K).fill(192.0);
  const thetaList = new Float64Array(K);
  const prevKind = new Int32Array(K).fill(PREV_BOS);
  const prevOdd = new Uint8Array(K);
  const prevDist = new Float64Array(K);
  const finished = new Uint8Array(K);
  const allEvents: GeneratedEvent[][] = Array.from({ length: K }, () => []);

  let pastK: ort.Tensor = new ort.Tensor("float32", new Float32Array(0), [N_LAYERS, bEff, N_HEADS, 0, HEAD_DIM]);
  let pastV: ort.Tensor = new ort.Tensor("float32", new Float32Array(0), [N_LAYERS, bEff, N_HEADS, 0, HEAD_DIM]);
  const prevTokens = new BigInt64Array(bEff * 11);
  const sm = autoDiff.sliderMultiplier;

  const runMicro = async (
    seqPrev: ort.Tensor,
    stage: number,
    tokA: Int32Array,
    tokB: Int32Array | null,
    resVal: Float32Array | null,
    curAudio: Float32Array,
  ) => {
    const aBuf = new BigInt64Array(bEff);
    const bBuf = new BigInt64Array(bEff);
    const rBuf = new Float32Array(bEff);
    for (let k = 0; k < K; k++) {
      aBuf[k] = BigInt(tokA[k]);
      bBuf[k] = tokB ? BigInt(tokB[k]) : 0n;
      rBuf[k] = resVal ? resVal[k] : 0;
      if (useCfg) {
        aBuf[K + k] = aBuf[k];
        bBuf[K + k] = bBuf[k];
        rBuf[K + k] = rBuf[k];
      }
    }
    return sessions.micro.run({
      seq_prev: seqPrev,
      stage: new ort.Tensor("int64", new BigInt64Array([BigInt(stage)]), [1]),
      tok_a: new ort.Tensor("int64", aBuf, [bEff]),
      tok_b: new ort.Tensor("int64", bBuf, [bEff]),
      res_val: new ort.Tensor("float32", rBuf, [bEff]),
      cur_audio: new ort.Tensor("float32", curAudio, [bEff, D_MODEL]),
    });
  };

  try {
    for (let stepI = 0; stepI < maxSteps; stepI++) {
      if (finished.every((f) => f === 1)) break;
      checkAbort();

      const cStates = new Float32Array(bEff * CURSOR_STATE_DIM);
      const laRaw = new Float32Array(bEff * NUM_LOOKAHEAD * 64);
      const stepBp = new Float32Array(bEff);

      for (let k = 0; k < K; k++) {
        const cs = core.encodeCursorState(
          exList[k],
          eyList[k],
          thetaList[k],
          prevKind[k],
          prevOdd[k] !== 0,
          prevDist[k],
        );
        cStates.set(cs, k * CURSOR_STATE_DIM);
        if (useCfg) cStates.set(cs, (K + k) * CURSOR_STATE_DIM);

        const s = curSlots[k];
        const bpVal = beatPos[Math.min(rawT - 1, s)];
        stepBp[k] = bpVal;
        if (useCfg) stepBp[K + k] = bpVal;

        const laDst = k * NUM_LOOKAHEAD * 64;
        for (let j = 0; j < NUM_LOOKAHEAD; j++) {
          const slotIdx = Math.max(0, Math.min(T - 1, s + LOOKAHEAD_OFFSETS[j]));
          laRaw.set(hDownData.subarray(slotIdx * 64, (slotIdx + 1) * 64), laDst + j * 64);
        }
        if (useCfg) {
          laRaw.set(laRaw.subarray(laDst, laDst + NUM_LOOKAHEAD * 64), (K + k) * NUM_LOOKAHEAD * 64);
        }
      }

      let outerOut: ort.InferenceSession.OnnxValueMapType;
      try {
        outerOut = await sessions.outer.run({
          step_idx: new ort.Tensor("float32", new Float32Array([stepI]), [1]),
          is_bos: new ort.Tensor("bool", new Uint8Array([stepI === 0 ? 1 : 0]), [1]),
          prev_tokens: new ort.Tensor("int64", prevTokens, [bEff, 11]),
          cursor_state: new ort.Tensor("float32", cStates, [bEff, CURSOR_STATE_DIM]),
          la_raw: new ort.Tensor("float32", laRaw, [bEff, NUM_LOOKAHEAD * 64]),
          step_beat_pos: new ort.Tensor("float32", stepBp, [bEff]),
          ada_params: adaTensor,
          beat_mask: beatMaskTensor,
          cross_k: crossKTensor,
          cross_v: crossVTensor,
          past_k: pastK,
          past_v: pastV,
        });
      } catch (err) {
        throw new Error(`[outer_step step=${stepI}, ${sessions.backend}] ${err instanceof Error ? err.message : String(err)}`);
      }

      // Release previous step's GPU KV buffers immediately
      safeDispose(pastK);
      safeDispose(pastV);
      pastK = outerOut.present_k;
      pastV = outerOut.present_v;
      const s0Tensor = outerOut.s0;

      // Micro-step 0: delta_tok
      const deltaLogits = applyCfg(outerOut.delta_logits.data as Float32Array, DELTA_VOCAB, K, 1.0);
      const deltaMask = new Uint8Array(K * DELTA_VOCAB).fill(1);
      const deltaTok = new Int32Array(K);
      const startSlots = new Int32Array(K);

      for (let k = 0; k < K; k++) {
        const mOff = k * DELTA_VOCAB;
        const rem = rawT - 1 - curSlots[k];
        if (finished[k] || rem <= 1) {
          deltaMask.fill(0, mOff, mOff + DELTA_VOCAB);
          deltaMask[mOff + DELTA_EOS] = 1;
        } else {
          if (prevKind[k] === PREV_CIRCLE || prevKind[k] === PREV_SKIP || curSlots[k] > 0) deltaMask[mOff + 0] = 0;
          if (rem < DELTA_MAX_GAP) deltaMask.fill(0, mOff + rem + 1, mOff + DELTA_MAX_GAP + 1);
          if (rem <= 48) deltaMask[mOff + DELTA_SKIP_48] = 0;
          if (curSlots[k] < Math.floor(0.9 * rawT)) deltaMask[mOff + DELTA_EOS] = 0;
        }
        const dtok = sampleCategoricalRow(deltaLogits, mOff, DELTA_VOCAB, input.temperature, input.topP, rng, deltaMask, mOff);
        deltaTok[k] = dtok;
        if (dtok === DELTA_EOS) {
          finished[k] = 1;
          startSlots[k] = curSlots[k];
        } else if (dtok === DELTA_SKIP_48) {
          startSlots[k] = Math.min(rawT - 1, curSlots[k] + 48);
        } else {
          startSlots[k] = Math.min(rawT - 1, curSlots[k] + dtok);
        }
      }

      const curAudio = new Float32Array(bEff * D_MODEL);
      for (let k = 0; k < K; k++) {
        const sl = startSlots[k];
        curAudio.set(hFineData.subarray(sl * D_MODEL, (sl + 1) * D_MODEL), k * D_MODEL);
        if (useCfg) curAudio.set(hFineData.subarray(sl * D_MODEL, (sl + 1) * D_MODEL), (K + k) * D_MODEL);
      }

      // Micro-step 1..5 (disposing intermediate GPU seq_out buffers immediately after each consumer)
      const m1 = await runMicro(s0Tensor, 1, deltaTok, null, null, curAudio);
      safeDispose(s0Tensor);
      const typeLogits = applyCfg(m1.type_nc.data as Float32Array, 6, K, 1.0);
      const typeNc = new Int32Array(K);
      for (let k = 0; k < K; k++) {
        if (startSlots[k] < Math.floor(0.9 * rawT)) {
          typeLogits[k * 6 + 4] -= 6.0;
          typeLogits[k * 6 + 5] -= 6.0;
        }
        typeNc[k] = sampleCategoricalRow(typeLogits, k * 6, 6, input.temperature, input.topP, rng);
      }

      const m2 = await runMicro(m1.seq_out, 2, typeNc, null, null, curAudio);
      safeDispose(m1.seq_out);
      const spanLogits = applyCfg(m2.span.data as Float32Array, SPAN_VOCAB, K, input.cfgScale);
      const repLogits = applyCfg(m2.repeat.data as Float32Array, REPEAT_VOCAB, K, input.cfgScale);
      const spanTok = new Int32Array(K);
      const repTok = new Int32Array(K);
      const spanMask = new Uint8Array(SPAN_VOCAB);

      for (let k = 0; k < K; k++) {
        const ot = typeNc[k] >> 1;
        spanMask.fill(1);
        spanMask[0] = 0;
        if (ot === OBJ_CIRCLE) {
          spanMask.fill(0);
          spanMask[0] = 1;
        } else if (ot === OBJ_SLIDER) {
          const rem = Math.max(1, rawT - 1 - startSlots[k]);
          if (rem < SPAN_VOCAB - 1) spanMask.fill(0, rem + 1);
        } else {
          spanMask[1] = 0;
          spanMask[2] = 0;
        }
        spanTok[k] = sampleCategoricalRow(spanLogits, k * SPAN_VOCAB, SPAN_VOCAB, input.temperature, input.topP, rng, spanMask);
        let r = sampleCategoricalRow(repLogits, k * REPEAT_VOCAB, REPEAT_VOCAB, input.temperature, input.topP, rng);
        if (ot !== OBJ_SLIDER) {
          r = 0;
        } else {
          const sp = Math.max(1, spanTok[k]);
          const maxR = Math.max(1, Math.min(REPEAT_VOCAB, Math.floor((rawT - 1 - startSlots[k]) / sp)));
          if (r + 1 > maxR) r = maxR - 1;
        }
        repTok[k] = r;
      }

      const m3 = await runMicro(m2.seq_out, 3, spanTok, repTok, null, curAudio);
      safeDispose(m2.seq_out);
      const svLogits = applyCfg(m3.sv.data as Float32Array, SV_TABLE.length, K, input.cfgScale);
      const svTok = new Int32Array(K);
      for (let k = 0; k < K; k++) {
        svTok[k] =
          (typeNc[k] >> 1) === OBJ_SLIDER
            ? sampleCategoricalRow(svLogits, k * SV_TABLE.length, SV_TABLE.length, input.temperature, input.topP, rng)
            : SV_DEFAULT_BIN;
      }

      const m4 = await runMicro(m3.seq_out, 4, svTok, null, null, curAudio);
      safeDispose(m3.seq_out);
      const distLogits = applyCfg(m4.dist.data as Float32Array, DIST_VOCAB, K, input.cfgScale);
      const distResPred = m4.dist_res.data as Float32Array;
      const distTok = new Int32Array(K);
      const distRes = new Float32Array(K);
      const pairMasks: Uint8Array[] = [];

      for (let k = 0; k < K; k++) {
        const dtTail = Math.max(1.0, slotTimeMs[startSlots[k]] - slotTimeMs[curSlots[k]]);
        const { validDist, validPair } = core.validPolarMasks(
          exList[k],
          eyList[k],
          thetaList[k],
          dtTail,
          prevKind[k] === PREV_SLIDER,
          24.0,
          true,
        );
        pairMasks.push(validPair);
        distTok[k] = sampleCategoricalRow(distLogits, k * DIST_VOCAB, DIST_VOCAB, input.temperature, input.topP, rng, validDist);
        distRes[k] = distTok[k] > 0 ? distResPred[k] : 0;
      }

      const m5 = await runMicro(m4.seq_out, 5, distTok, null, distRes, curAudio);
      safeDispose(m4.seq_out);
      const angLogits = applyCfg(m5.angle.data as Float32Array, ANGLE_VOCAB, K, input.cfgScale);
      const angResPred = m5.angle_res.data as Float32Array;
      const angTok = new Int32Array(K);
      const angRes = new Float32Array(K);
      const hxList = new Float64Array(K);
      const hyList = new Float64Array(K);
      const thetaInList = new Float64Array(K);
      const plList = new Float64Array(K);

      for (let k = 0; k < K; k++) {
        const angMaskOffset = distTok[k] * ANGLE_VOCAB;
        angTok[k] = sampleCategoricalRow(
          angLogits,
          k * ANGLE_VOCAB,
          ANGLE_VOCAB,
          input.temperature,
          input.topP,
          rng,
          pairMasks[k],
          angMaskOffset,
        );
        angRes[k] = distTok[k] > 0 ? angResPred[k] : 0;

        const dPx = dequantizeDist(distTok[k], distRes[k]);
        if (distTok[k] === 0) {
          hxList[k] = exList[k];
          hyList[k] = eyList[k];
          thetaInList[k] = thetaList[k];
        } else {
          const absA = wrapAngle(thetaList[k] + dequantizeAngle(angTok[k], angRes[k]));
          hxList[k] = Math.max(8.0, Math.min(PLAYFIELD_W - 8.0, exList[k] + dPx * Math.cos(absA)));
          hyList[k] = Math.max(8.0, Math.min(PLAYFIELD_H - 8.0, eyList[k] + dPx * Math.sin(absA)));
          thetaInList[k] = absA;
        }
        if ((typeNc[k] >> 1) === OBJ_SLIDER) {
          const sp = Math.max(1, spanTok[k]);
          const rp = repTok[k] + 1;
          const eSlot = Math.min(rawT - 1, startSlots[k] + sp * rp);
          const sb = Math.max(1e-3, (beatPos[eSlot] - beatPos[startSlots[k]]) / rp);
          plList[k] = Math.max(MIN_SLIDER_SCALE_PX, sb * 100.0 * sm * SV_TABLE[svTok[k]]);
        }
      }

      const anySlider = Array.from(
        { length: K },
        (_, k) => !finished[k] && deltaTok[k] < DELTA_SKIP_48 && (typeNc[k] >> 1) === OBJ_SLIDER,
      ).some(Boolean);
      const exitAngTok = new Int32Array(K).fill(SLIDER_EXIT_VOCAB >> 1);
      const crTok = new Int32Array(K).fill(CHORD_RATIO_VOCAB - 1);
      const c1aTok = new Int32Array(K);
      const c1pTok = new Int32Array(K).fill(C_PERP_ZERO_BIN);
      const c2aTok = new Int32Array(K);
      const c2pTok = new Int32Array(K).fill(C_PERP_ZERO_BIN);

      if (anySlider) {
        const m6 = await runMicro(m5.seq_out, 6, angTok, null, angRes, curAudio);
        safeDispose(m5.seq_out);
        const exitLogits = applyCfg(m6.exit_ang.data as Float32Array, SLIDER_EXIT_VOCAB, K, input.cfgScale);
        for (let k = 0; k < K; k++) {
          if ((typeNc[k] >> 1) === OBJ_SLIDER) {
            const exMask = core.validSliderExitMask(hxList[k], hyList[k], thetaInList[k], plList[k], 12.0);
            exitAngTok[k] = sampleCategoricalRow(exitLogits, k * SLIDER_EXIT_VOCAB, SLIDER_EXIT_VOCAB, input.temperature, input.topP, rng, exMask);
          }
        }
        const m7 = await runMicro(m6.seq_out, 7, exitAngTok, null, null, curAudio);
        safeDispose(m6.seq_out);
        const crLogits = applyCfg(m7.chord_ratio.data as Float32Array, CHORD_RATIO_VOCAB, K, input.cfgScale);
        const c1aLogits = applyCfg(m7.c1_along.data as Float32Array, 21, K, input.cfgScale);
        for (let k = 0; k < K; k++) {
          crTok[k] = sampleCategoricalRow(crLogits, k * CHORD_RATIO_VOCAB, CHORD_RATIO_VOCAB, input.temperature, input.topP, rng);
          c1aTok[k] = sampleCategoricalRow(c1aLogits, k * 21, 21, input.temperature, input.topP, rng);
        }
        const m8 = await runMicro(m7.seq_out, 8, crTok, c1aTok, null, curAudio);
        safeDispose(m7.seq_out);
        const c1pLogits = applyCfg(m8.c1_perp.data as Float32Array, 33, K, input.cfgScale);
        const c2aLogits = applyCfg(m8.c2_along.data as Float32Array, 21, K, input.cfgScale);
        for (let k = 0; k < K; k++) {
          c1pTok[k] = sampleCategoricalRow(c1pLogits, k * 33, 33, input.temperature, input.topP, rng);
          c2aTok[k] = sampleCategoricalRow(c2aLogits, k * 21, 21, input.temperature, input.topP, rng);
        }
        const m9 = await runMicro(m8.seq_out, 9, c1pTok, c2aTok, null, curAudio);
        safeDispose(m8.seq_out);
        const c2pLogits = applyCfg(m9.c2_perp.data as Float32Array, 33, K, input.cfgScale);
        safeDispose(m9.seq_out);
        for (let k = 0; k < K; k++) {
          c2pTok[k] = sampleCategoricalRow(c2pLogits, k * 33, 33, input.temperature, input.topP, rng);
        }
      } else {
        safeDispose(m5.seq_out);
      }

      // Advance physical state & record events via unified Blood core
      for (let k = 0; k < K; k++) {
        const dtok = deltaTok[k];
        if (!finished[k] && dtok !== DELTA_EOS) {
          if (dtok === DELTA_SKIP_48) {
            curSlots[k] = startSlots[k];
            prevKind[k] = PREV_SKIP;
            prevOdd[k] = 0;
            typeNc[k] = 0;
            spanTok[k] = 0;
            repTok[k] = 0;
            svTok[k] = SV_DEFAULT_BIN;
            distTok[k] = 0;
            angTok[k] = ANGLE_VOCAB >> 1;
            exitAngTok[k] = SLIDER_EXIT_VOCAB >> 1;
            crTok[k] = CHORD_RATIO_VOCAB - 1;
            c1pTok[k] = C_PERP_ZERO_BIN;
            c2pTok[k] = C_PERP_ZERO_BIN;
          } else {
            const sSlot = startSlots[k];
            const tMs = slotTimeMs[sSlot];
            const ot = typeNc[k] >> 1;
            const nc = allEvents[k].length === 0 ? true : (typeNc[k] & 1) === 1;
            if (ot === OBJ_SPINNER) {
              const sp = Math.max(1, spanTok[k]);
              const eSlot = Math.min(rawT - 1, sSlot + sp * 4);
              allEvents[k].push({ objType: OBJ_SPINNER, newCombo: nc, timeMs: tMs, endTimeMs: slotTimeMs[eSlot], x: 256, y: 192 });
              curSlots[k] = eSlot;
              exList[k] = 256;
              eyList[k] = 192;
              prevKind[k] = PREV_SPINNER;
              prevOdd[k] = 0;
              prevDist[k] = 0;
              distTok[k] = 0;
              angTok[k] = ANGLE_VOCAB >> 1;
              exitAngTok[k] = SLIDER_EXIT_VOCAB >> 1;
              crTok[k] = CHORD_RATIO_VOCAB - 1;
              c1pTok[k] = C_PERP_ZERO_BIN;
              c2pTok[k] = C_PERP_ZERO_BIN;
            } else if (ot === OBJ_CIRCLE) {
              const dPx = Math.hypot(hxList[k] - exList[k], hyList[k] - eyList[k]);
              allEvents[k].push({ objType: OBJ_CIRCLE, newCombo: nc, timeMs: tMs, endTimeMs: tMs, x: hxList[k], y: hyList[k] });
              curSlots[k] = sSlot;
              exList[k] = hxList[k];
              eyList[k] = hyList[k];
              thetaList[k] = thetaInList[k];
              prevKind[k] = PREV_CIRCLE;
              prevOdd[k] = 0;
              prevDist[k] = dPx;
              exitAngTok[k] = SLIDER_EXIT_VOCAB >> 1;
              crTok[k] = CHORD_RATIO_VOCAB - 1;
              c1pTok[k] = C_PERP_ZERO_BIN;
              c2pTok[k] = C_PERP_ZERO_BIN;
            } else {
              const dPx = Math.hypot(hxList[k] - exList[k], hyList[k] - eyList[k]);
              const sp = Math.max(1, spanTok[k]);
              const rp = repTok[k] + 1;
              const svm = SV_TABLE[svTok[k]];
              const eSlot = Math.min(rawT - 1, sSlot + sp * rp);
              const uVec = core.decodeSliderCurve(
                thetaInList[k],
                exitAngTok[k],
                crTok[k],
                c1aTok[k],
                c1pTok[k],
                c2aTok[k],
                c2pTok[k],
              );
              allEvents[k].push({
                objType: OBJ_SLIDER,
                newCombo: nc,
                timeMs: tMs,
                endTimeMs: slotTimeMs[eSlot],
                x: hxList[k],
                y: hyList[k],
                pixelLength: plList[k],
                repeats: rp,
                svMult: svm,
                uVec,
              });
              curSlots[k] = eSlot;
              const [nex, ney, neth] = core.advanceSliderCursor(hxList[k], hyList[k], uVec, plList[k], rp, thetaInList[k]);
              exList[k] = nex;
              eyList[k] = ney;
              thetaList[k] = neth;
              prevKind[k] = PREV_SLIDER;
              prevOdd[k] = rp % 2 === 1 ? 1 : 0;
              prevDist[k] = dPx;
            }
          }
        }

        const row = [
          deltaTok[k], typeNc[k], spanTok[k], repTok[k], svTok[k],
          distTok[k], angTok[k], exitAngTok[k], crTok[k], c1pTok[k], c2pTok[k],
        ];
        for (let j = 0; j < 11; j++) {
          prevTokens[k * 11 + j] = BigInt(row[j]);
          if (useCfg) prevTokens[(K + k) * 11 + j] = BigInt(row[j]);
        }
      }

      if (stepI % 16 === 0) {
        let maxSlot = 0;
        for (let k = 0; k < K; k++) if (curSlots[k] > maxSlot) maxSlot = curSlots[k];
        const songProg = Math.min(1, maxSlot / Math.max(1, rawT - 1));
        onProgress({
          stage: "sample",
          label: `Generating beatmap (${Math.round(songProg * 100)}% · ${allEvents[0].length} objects · Bo${K})`,
          fraction: 0.36 + 0.56 * songProg,
          backend: sessions.backend,
        });
      }
    }
  } finally {
    // Always release GPU-resident buffers
    safeDispose(pastK);
    safeDispose(pastV);
    safeDispose(beatMaskTensor);
    safeDispose(crossKTensor);
    safeDispose(crossVTensor);
    safeDispose(adaTensor);
  }

  // 5. Score candidates in one unified Blood WASM call (`mappu_score_candidate`)
  onProgress({
    stage: "score",
    label: `Scoring ${K} candidates with Blood rosu-pp WASM...`,
    fraction: 0.94,
    backend: sessions.backend,
  });

  const fileMeta = parseArtistTitleFromFilename(input.audioFileName);
  const artist = input.artistOverride.trim() || refArtist || fileMeta.artist;
  const title = input.titleOverride.trim() || refTitle || fileMeta.title;
  const version = `Mappu ${input.targetSr.toFixed(1)}*`;
  const audioExt = (input.audioFileName.split(".").pop() || "mp3").toLowerCase();
  const audioFilename = `audio.${audioExt}`;

  const osuOpts = {
    title,
    artist,
    creator: "Mappu",
    version,
    audioFilename,
    circleSize: input.circleSize,
    approachRate: autoDiff.approachRate,
    overallDifficulty: autoDiff.overallDifficulty,
    hpDrainRate: autoDiff.hpDrainRate,
    sliderMultiplier: autoDiff.sliderMultiplier,
  };

  let bestScore = Infinity;
  let bestIdx = 0;
  let bestOsu = "";
  let bestEvents: GeneratedEvent[] = [];
  let bestRating: BeatmapRating | null = null;

  for (let k = 0; k < K; k++) {
    if (allEvents[k].length < 8) continue;
    const { osuText, resolvedEvents } = decodeToOsu(core, slotTimeMs, redlines, allEvents[k], osuOpts);
    try {
      const scored = core.scoreCandidate(osuText, input.targetSr, input.circleSize, true);
      if (!(scored.rating.stars > 0.1)) continue;
      if (scored.score < bestScore) {
        bestScore = scored.score;
        bestIdx = k;
        bestOsu = osuText;
        bestEvents = resolvedEvents;
        bestRating = scored.rating;
      }
    } catch {
      // Skip degenerate candidate
    }
  }

  if (!bestOsu || !bestRating) {
    const fb = decodeToOsu(core, slotTimeMs, redlines, allEvents[0] ?? [], osuOpts);
    bestOsu = fb.osuText;
    bestEvents = fb.resolvedEvents;
    [bestRating] = core.rateBeatmap(bestOsu, { clockRates: [1.0], lazer: true });
  }

  const safeBase = sanitizeFilename(`${artist} - ${title} (${version})`);
  const osuFilename = `${safeBase}.osu`;
  const oszFilename = `${safeBase}.osz`;
  const oszBytes = buildOszBytes(bestOsu, osuFilename, input.audioBytes, audioFilename);

  return {
    osuText: bestOsu,
    oszBytes,
    oszFilename,
    osuFilename,
    audioFilename,
    title,
    artist,
    version,
    durationMs: input.durationMs,
    redlines,
    events: bestEvents,
    rating: bestRating,
    bestCandidate: bestIdx + 1,
    totalCandidates: K,
    elapsedSec: (performance.now() - t0) / 1000,
    backend: sessions.backend,
    circleSize: input.circleSize,
    approachRate: autoDiff.approachRate,
  };
}
