/** Module-scoped store for non-serializable browser handles (File, Audio, GenerationResult).
 *
 * Keeps the Effect UI Model 100% plain serializable Schema data while holding
 * large binary blobs and the HTMLAudioElement preview handle outside the model.
 */

import type { GenerationResult } from "./engine/inference.ts";

class RuntimeStore {
  audioFile: File | null = null;
  refFile: File | null = null;
  result: GenerationResult | null = null;

  private audioEl: HTMLAudioElement | null = null;
  private audioUrl: string | null = null;

  setAudioFile(file: File | null): void {
    this.stopAudio();
    if (this.audioUrl) {
      URL.revokeObjectURL(this.audioUrl);
      this.audioUrl = null;
    }
    this.audioFile = file;
    if (file && typeof Audio !== "undefined" && typeof URL !== "undefined") {
      this.audioUrl = URL.createObjectURL(file);
      this.audioEl = new Audio(this.audioUrl);
      this.audioEl.preload = "auto";
    } else {
      this.audioEl = null;
    }
  }

  setRefFile(file: File | null): void {
    this.refFile = file;
  }

  setResult(result: GenerationResult | null): void {
    this.result = result;
  }

  playAudio(fromMs?: number): boolean {
    if (!this.audioEl) return false;
    if (fromMs !== undefined && Number.isFinite(fromMs)) {
      this.audioEl.currentTime = Math.max(0, fromMs / 1000);
    }
    void this.audioEl.play().catch(() => {
      // Ignore autoplay restriction if triggered outside gesture
    });
    return true;
  }

  pauseAudio(): void {
    if (this.audioEl && !this.audioEl.paused) {
      this.audioEl.pause();
    }
  }

  stopAudio(): void {
    if (this.audioEl) {
      this.audioEl.pause();
      this.audioEl.currentTime = 0;
    }
  }

  seekAudio(ms: number): void {
    if (this.audioEl && Number.isFinite(ms)) {
      const dur = Number.isFinite(this.audioEl.duration) ? this.audioEl.duration : ms / 1000;
      this.audioEl.currentTime = Math.max(0, Math.min(dur, ms / 1000));
    }
  }

  getAudioTimeMs(): number {
    if (!this.audioEl) return 0;
    return this.audioEl.currentTime * 1000;
  }

  isAudioEnded(): boolean {
    return this.audioEl ? this.audioEl.ended : false;
  }
}

export const runtimeStore = new RuntimeStore();
