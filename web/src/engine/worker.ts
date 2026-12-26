/** Dedicated Web Worker running Stereo HPSS DSP, ONNX WebGPU/WASM inference, and Blood WASM scoring off the UI thread. */

import {
  runBeatmapGeneration,
  type GenerationResult,
  type ProgressUpdate,
  type WorkerGenerateInput,
} from "./inference.ts";

export type WorkerRequest =
  | { readonly type: "generate"; readonly id: number; readonly input: WorkerGenerateInput }
  | { readonly type: "cancel"; readonly id: number };

export type WorkerResponse =
  | { readonly type: "progress"; readonly id: number; readonly progress: ProgressUpdate }
  | { readonly type: "result"; readonly id: number; readonly result: GenerationResult }
  | { readonly type: "aborted"; readonly id: number }
  | { readonly type: "error"; readonly id: number; readonly message: string };

const controllers = new Map<number, AbortController>();

self.addEventListener("message", (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  if (msg.type === "cancel") {
    const c = controllers.get(msg.id);
    if (c) c.abort();
    return;
  }

  if (msg.type === "generate") {
    const controller = new AbortController();
    controllers.set(msg.id, controller);

    void runBeatmapGeneration(
      msg.input,
      (progress) => {
        const resp: WorkerResponse = { type: "progress", id: msg.id, progress };
        self.postMessage(resp);
      },
      controller.signal,
    ).then(
      (result) => {
        controllers.delete(msg.id);
        const resp: WorkerResponse = { type: "result", id: msg.id, result };
        // Transfer the .osz binary buffer zero-copy back to main thread
        self.postMessage(resp, { transfer: [result.oszBytes.buffer] });
      },
      (err: unknown) => {
        controllers.delete(msg.id);
        if (err instanceof DOMException && err.name === "AbortError") {
          const resp: WorkerResponse = { type: "aborted", id: msg.id };
          self.postMessage(resp);
          return;
        }
        const message = err instanceof Error ? err.message : String(err);
        const resp: WorkerResponse = { type: "error", id: msg.id, message };
        self.postMessage(resp);
      },
    );
  }
});
