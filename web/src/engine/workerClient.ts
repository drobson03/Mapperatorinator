/** Main-thread Web Worker client for Mappu generation.
 *
 * Decodes audio via native Web Audio API on the main thread, then transfers PCM & raw
 * bytes zero-copy into a persistent module Web Worker so DSP, ONNX WebGPU/WASM inference,
 * and Blood WASM scoring never block UI rendering or 60 FPS Canvas animations.
 */

import { decodeAudioToStereo22k } from "./audioSpec.ts";
import type { GenerateParams, GenerationResult, ProgressUpdate, WorkerGenerateInput } from "./inference.ts";
import type { WorkerRequest, WorkerResponse } from "./worker.ts";

export interface BrowserGenerateRequest extends GenerateParams {
  readonly audioFile: File;
  readonly refFile?: File | null;
}

let sharedWorker: Worker | null = null;
let nextRequestId = 1;

function getWorker(): Worker {
  if (!sharedWorker) {
    sharedWorker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  }
  return sharedWorker;
}

function resetWorker(): void {
  if (sharedWorker) {
    sharedWorker.terminate();
    sharedWorker = null;
  }
}

export interface WebGpuCheck {
  readonly available: boolean;
  readonly detail: string;
}

export async function detectWebGpuSupport(): Promise<WebGpuCheck> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { available: false, detail: "navigator.gpu not exposed by this browser" };
  }
  try {
    const gpu = (
      navigator as unknown as {
        gpu: {
          requestAdapter: (opts?: { powerPreference?: string }) => Promise<{
            info?: { vendor?: string; architecture?: string; description?: string };
            requestDevice: () => Promise<unknown>;
          } | null>;
        };
      }
    ).gpu;
    const adapter = (await gpu.requestAdapter({ powerPreference: "high-performance" })) ?? (await gpu.requestAdapter());
    if (!adapter) {
      return {
        available: false,
        detail: "requestAdapter() returned null (on Linux Chromium/Chrome, enable chrome://flags/#enable-unsafe-webgpu)",
      };
    }
    const info = adapter.info;
    const label = [info?.vendor, info?.description || info?.architecture].filter(Boolean).join(" ").trim();
    return { available: true, detail: label || "WebGPU adapter ready" };
  } catch (err) {
    return { available: false, detail: err instanceof Error ? err.message : String(err) };
  }
}

export async function generateBeatmapInWorker(
  req: BrowserGenerateRequest,
  onProgress: (p: ProgressUpdate) => void,
  signal?: AbortSignal,
): Promise<GenerationResult> {
  if (signal?.aborted) throw new DOMException("Generation cancelled", "AbortError");

  onProgress({
    stage: "audio",
    label: "Decoding audio via Web Audio API...",
    fraction: 0.01,
  });

  const audioRawBuf = await req.audioFile.arrayBuffer();
  const audioBytesCopy = new Uint8Array(audioRawBuf.slice(0));
  const decoded = await decodeAudioToStereo22k(audioRawBuf);
  if (signal?.aborted) throw new DOMException("Generation cancelled", "AbortError");

  let refBytes: Uint8Array | null = null;
  let refFileName: string | null = null;
  if (req.refFile) {
    refBytes = new Uint8Array(await req.refFile.arrayBuffer());
    refFileName = req.refFile.name;
  }
  if (signal?.aborted) throw new DOMException("Generation cancelled", "AbortError");

  const worker = getWorker();
  const id = nextRequestId++;
  const wasmUrl = new URL("/mappu_core.wasm", window.location.origin).href;

  const input: WorkerGenerateInput = {
    precision: req.precision,
    targetSr: req.targetSr,
    circleSize: req.circleSize,
    candidates: req.candidates,
    cfgScale: req.cfgScale,
    temperature: req.temperature,
    topP: req.topP,
    posTags: req.posTags,
    negTags: req.negTags,
    mapperUserId: req.mapperUserId,
    manualBpm: req.manualBpm,
    manualOffsetMs: req.manualOffsetMs,
    titleOverride: req.titleOverride,
    artistOverride: req.artistOverride,
    seed: req.seed,
    left: decoded.left,
    right: decoded.right,
    sampleRate: decoded.sampleRate,
    durationMs: decoded.durationMs,
    audioBytes: audioBytesCopy,
    audioFileName: req.audioFile.name,
    refBytes,
    refFileName,
    wasmUrl,
  };

  const transfers: Transferable[] = [
    decoded.left.buffer,
    decoded.right.buffer,
    audioBytesCopy.buffer,
  ];
  if (refBytes) transfers.push(refBytes.buffer);

  return new Promise<GenerationResult>((resolve, reject) => {
    let settled = false;
    let killTimer: ReturnType<typeof setTimeout> | null = null;

    const cleanup = () => {
      if (killTimer) clearTimeout(killTimer);
      worker.removeEventListener("message", onMessage);
      worker.removeEventListener("error", onError);
      signal?.removeEventListener("abort", onAbort);
    };

    const onMessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      if (msg.id !== id) return;
      if (msg.type === "progress") {
        onProgress(msg.progress);
      } else if (msg.type === "result") {
        settled = true;
        cleanup();
        resolve(msg.result);
      } else if (msg.type === "aborted") {
        settled = true;
        cleanup();
        reject(new DOMException("Generation cancelled", "AbortError"));
      } else if (msg.type === "error") {
        settled = true;
        cleanup();
        reject(new Error(msg.message));
      }
    };

    const onError = (ev: ErrorEvent) => {
      if (settled) return;
      settled = true;
      cleanup();
      resetWorker();
      reject(new Error(ev.message || "Web Worker crashed during inference"));
    };

    const onAbort = () => {
      if (settled) return;
      const cancelMsg: WorkerRequest = { type: "cancel", id };
      worker.postMessage(cancelMsg);
      // Force-terminate worker if stuck inside a synchronous WASM/FFT block
      killTimer = setTimeout(() => {
        if (!settled) {
          settled = true;
          cleanup();
          resetWorker();
          reject(new DOMException("Generation cancelled", "AbortError"));
        }
      }, 600);
    };

    worker.addEventListener("message", onMessage);
    worker.addEventListener("error", onError);
    signal?.addEventListener("abort", onAbort, { once: true });

    const reqMsg: WorkerRequest = { type: "generate", id, input };
    worker.postMessage(reqMsg, transfers);
  });
}
