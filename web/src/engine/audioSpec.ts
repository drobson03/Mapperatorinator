/** Browser-native stereo HPSS-Mel + onset flux extractor & Stage-0 auto-timing.
 *
 * Exact mathematical port of `mappu/rhythm/audio_spec.py` and `mappu/inference/timing_refine.py`.
 */

import { unzipSync, strFromU8 } from "fflate";

export const AUDIO_SPEC_DIM = 128;
export const SPEC_SAMPLE_RATE = 22050;
export const SPEC_N_FFT = 1024;
export const SPEC_HOP_LENGTH = 220;
export const SPEC_N_MELS = 32;
export const SPEC_INT8_SCALE = 31.0;

export type Redline = readonly [offsetMs: number, msPerBeat: number, meter: number];
export type TimingTableEntry = readonly [offsetMs: number, value: number, uninherited: boolean, kiai: boolean];

export interface DecodedStereoAudio {
  readonly left: Float32Array;
  readonly right: Float32Array;
  readonly sampleRate: number;
  readonly durationMs: number;
}

export interface ReferenceBeatmapInfo {
  readonly redlines: Redline[];
  readonly allTps: TimingTableEntry[];
  readonly title: string;
  readonly artist: string;
}

// ---------- Fast Radix-2 FFT (size 1024) ----------

const FFT_N = SPEC_N_FFT;
const BIT_REV = new Uint16Array(FFT_N);
const COS_TAB = new Float32Array(FFT_N / 2);
const SIN_TAB = new Float32Array(FFT_N / 2);
const HANN_WIN = new Float32Array(FFT_N);

(() => {
  const bits = Math.log2(FFT_N);
  for (let i = 0; i < FFT_N; i++) {
    let x = i;
    let y = 0;
    for (let b = 0; b < bits; b++) {
      y = (y << 1) | (x & 1);
      x >>= 1;
    }
    BIT_REV[i] = y;
  }
  for (let i = 0; i < FFT_N / 2; i++) {
    const a = (-2 * Math.PI * i) / FFT_N;
    COS_TAB[i] = Math.cos(a);
    SIN_TAB[i] = Math.sin(a);
  }
  // Matches torch.hann_window(1024, periodic=True)
  for (let i = 0; i < FFT_N; i++) {
    HANN_WIN[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / FFT_N));
  }
})();

function fftInPlace(re: Float32Array, im: Float32Array): void {
  const n = FFT_N;
  for (let i = 0; i < n; i++) {
    const j = BIT_REV[i];
    if (j > i) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k++) {
        const idx = k * step;
        const wr = COS_TAB[idx];
        const wi = SIN_TAB[idx];
        const u = start + k;
        const v = u + half;
        const tr = wr * re[v] - wi * im[v];
        const ti = wr * im[v] + wi * re[v];
        re[v] = re[u] - tr;
        im[v] = im[u] - ti;
        re[u] += tr;
        im[u] += ti;
      }
    }
  }
}

// ---------- Slaney Mel Filterbank (32 x 513) ----------

function hzToMel(hz: number): number {
  return 2595.0 * Math.log10(1.0 + hz / 700.0);
}
function melToHz(mel: number): number {
  return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
}

const MEL_FB_CACHE = new Map<number, Float32Array>();

function getMelFilterbank(sr = SPEC_SAMPLE_RATE): Float32Array {
  const existing = MEL_FB_CACHE.get(sr);
  if (existing) return existing;
  const nFreqs = FFT_N / 2 + 1;
  const fMin = 30.0;
  const fMax = Math.min(11025.0, sr / 2.0);
  const mMin = hzToMel(fMin);
  const mMax = hzToMel(fMax);
  const fPts = new Float64Array(SPEC_N_MELS + 2);
  for (let i = 0; i < SPEC_N_MELS + 2; i++) {
    fPts[i] = melToHz(mMin + ((mMax - mMin) * i) / (SPEC_N_MELS + 1));
  }
  const fb = new Float32Array(SPEC_N_MELS * nFreqs);
  const df = (sr / 2.0) / (nFreqs - 1);
  for (let m = 0; m < SPEC_N_MELS; m++) {
    const fl = fPts[m];
    const fc = fPts[m + 1];
    const fr = fPts[m + 2];
    const enorm = 2.0 / Math.max(1e-6, fr - fl);
    const row = m * nFreqs;
    for (let f = 0; f < nFreqs; f++) {
      const hz = f * df;
      const up = (hz - fl) / Math.max(1e-6, fc - fl);
      const down = (fr - hz) / Math.max(1e-6, fr - fc);
      const w = Math.max(0, Math.min(up, down));
      fb[row + f] = w * enorm;
    }
  }
  MEL_FB_CACHE.set(sr, fb);
  return fb;
}

function reflectIndex(i: number, n: number): number {
  if (n <= 1) return 0;
  let idx = i;
  while (idx < 0 || idx >= n) {
    if (idx < 0) idx = -idx;
    if (idx >= n) idx = 2 * n - 2 - idx;
  }
  return idx;
}

function stftMagnitude(signal: Float32Array, hopLength: number): { mag: Float32Array; nFreqs: number; nFrames: number } {
  const n = signal.length;
  const pad = FFT_N >> 1;
  const paddedLen = n + 2 * pad;
  const nFrames = Math.floor((paddedLen - FFT_N) / hopLength) + 1;
  const nFreqs = (FFT_N >> 1) + 1;
  const mag = new Float32Array(nFreqs * nFrames);
  const re = new Float32Array(FFT_N);
  const im = new Float32Array(FFT_N);

  for (let t = 0; t < nFrames; t++) {
    const base = t * hopLength - pad;
    for (let k = 0; k < FFT_N; k++) {
      const sIdx = base + k;
      const sample = sIdx >= 0 && sIdx < n ? signal[sIdx] : signal[reflectIndex(sIdx, n)];
      re[k] = sample * HANN_WIN[k];
      im[k] = 0;
    }
    fftInPlace(re, im);
    for (let f = 0; f < nFreqs; f++) {
      mag[f * nFrames + t] = Math.hypot(re[f], im[f]);
    }
  }
  return { mag, nFreqs, nFrames };
}

/** Decode any browser-supported audio File/ArrayBuffer into 22.05 kHz stereo Float32 PCM. */
export async function decodeAudioToStereo22k(audioBytes: ArrayBuffer): Promise<DecodedStereoAudio> {
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const tmpCtx = new AudioCtx();
  let decoded: AudioBuffer;
  try {
    decoded = await tmpCtx.decodeAudioData(audioBytes.slice(0));
  } finally {
    await tmpCtx.close().catch(() => {});
  }

  const targetFrames = Math.max(FFT_N, Math.ceil(decoded.duration * SPEC_SAMPLE_RATE));
  const offline = new OfflineAudioContext(2, targetFrames, SPEC_SAMPLE_RATE);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  const left = new Float32Array(rendered.getChannelData(0));
  const right =
    rendered.numberOfChannels >= 2
      ? new Float32Array(rendered.getChannelData(1))
      : new Float32Array(left);
  return {
    left,
    right,
    sampleRate: SPEC_SAMPLE_RATE,
    durationMs: (1000.0 * left.length) / SPEC_SAMPLE_RATE,
  };
}

/** Exact port of `compute_stereo_hpss_spec` -> Int8Array of shape `(nFrames, 128)`. */
export function computeStereoHpssSpec(
  left: Float32Array,
  right: Float32Array,
  sampleRate = SPEC_SAMPLE_RATE,
): { specInt8: Int8Array; nFrames: number } {
  const n = Math.min(left.length, right.length);
  const mid = new Float32Array(n);
  const side = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    mid[i] = 0.5 * (left[i] + right[i]);
    side[i] = 0.5 * (left[i] - right[i]);
  }

  const mStft = stftMagnitude(mid, SPEC_HOP_LENGTH);
  const sStft = stftMagnitude(side, SPEC_HOP_LENGTH);
  const nFreqs = mStft.nFreqs;
  const T = mStft.nFrames;
  const mMag = mStft.mag;
  const sMag = sStft.mag;

  // 2D HPSS via exact avg_pool2d(1,17,pad=(0,8)) & avg_pool2d(17,1,pad=(8,0)) with zero-padding
  // Note: PyTorch F.avg_pool2d default count_include_pad=True divides by 17 everywhere.
  const mHarm = new Float32Array(nFreqs * T);
  const mPerc = new Float32Array(nFreqs * T);

  // Compute harmonic (time) and percussive (freq) box averages
  const harmEnv = new Float32Array(nFreqs * T);
  const percEnv = new Float32Array(nFreqs * T);

  // Horizontal (time) 17-tap average per freq row
  const inv17 = 1.0 / 17.0;
  for (let f = 0; f < nFreqs; f++) {
    const row = f * T;
    let acc = 0.0;
    for (let t = 0; t <= Math.min(8, T - 1); t++) acc += mMag[row + t];
    for (let t = 0; t < T; t++) {
      harmEnv[row + t] = acc * inv17;
      const addIdx = t + 9;
      if (addIdx < T) acc += mMag[row + addIdx];
      const subIdx = t - 8;
      if (subIdx >= 0) acc -= mMag[row + subIdx];
    }
  }

  // Vertical (freq) 17-tap average per time col
  for (let t = 0; t < T; t++) {
    let acc = 0.0;
    for (let f = 0; f <= Math.min(8, nFreqs - 1); f++) acc += mMag[f * T + t];
    for (let f = 0; f < nFreqs; f++) {
      percEnv[f * T + t] = acc * inv17;
      const addF = f + 9;
      if (addF < nFreqs) acc += mMag[addF * T + t];
      const subF = f - 8;
      if (subF >= 0) acc -= mMag[subF * T + t];
    }
  }

  for (let idx = 0; idx < nFreqs * T; idx++) {
    const h2 = harmEnv[idx] * harmEnv[idx];
    const p2 = percEnv[idx] * percEnv[idx];
    const denom = Math.max(1e-8, h2 + p2);
    const v = mMag[idx];
    mHarm[idx] = v * (h2 / denom);
    mPerc[idx] = v * (p2 / denom);
  }

  const fb = getMelFilterbank(sampleRate);
  const feat = new Float32Array(T * AUDIO_SPEC_DIM);

  // Sparse non-zero ranges per mel bin for blazingly fast matmul
  const melRanges: Array<[number, number]> = [];
  for (let m = 0; m < SPEC_N_MELS; m++) {
    const row = m * nFreqs;
    let lo = nFreqs;
    let hi = -1;
    for (let f = 0; f < nFreqs; f++) {
      if (fb[row + f] > 0) {
        if (f < lo) lo = f;
        hi = f;
      }
    }
    melRanges.push([lo, hi]);
  }

  for (let m = 0; m < SPEC_N_MELS; m++) {
    const [lo, hi] = melRanges[m];
    const fbRow = m * nFreqs;
    for (let t = 0; t < T; t++) {
      let sh = 0.0;
      let sp = 0.0;
      let ss = 0.0;
      for (let f = lo; f <= hi; f++) {
        const w = fb[fbRow + f];
        const idx = f * T + t;
        sh += w * mHarm[idx];
        sp += w * mPerc[idx];
        ss += w * sMag[idx];
      }
      const outBase = t * AUDIO_SPEC_DIM;
      feat[outBase + m] = Math.log1p(10.0 * sh);
      feat[outBase + 32 + m] = Math.log1p(10.0 * sp);
      feat[outBase + 64 + m] = Math.log1p(10.0 * ss);
    }
  }

  // Multi-band positive onset flux: relu(dp) + 0.5 * relu(dh)
  for (let t = 1; t < T; t++) {
    const cur = t * AUDIO_SPEC_DIM;
    const prev = (t - 1) * AUDIO_SPEC_DIM;
    for (let m = 0; m < SPEC_N_MELS; m++) {
      const dp = Math.max(0.0, feat[cur + 32 + m] - feat[prev + 32 + m]);
      const dh = Math.max(0.0, feat[cur + m] - feat[prev + m]);
      feat[cur + 96 + m] = dp + 0.5 * dh;
    }
  }

  // Per-song per-channel z-normalization (Bessel-corrected std matching torch.std)
  const specInt8 = new Int8Array(T * AUDIO_SPEC_DIM);
  const denomVar = Math.max(1, T - 1);
  for (let c = 0; c < AUDIO_SPEC_DIM; c++) {
    let sum = 0.0;
    for (let t = 0; t < T; t++) sum += feat[t * AUDIO_SPEC_DIM + c];
    const mean = sum / T;
    let varSum = 0.0;
    for (let t = 0; t < T; t++) {
      const d = feat[t * AUDIO_SPEC_DIM + c] - mean;
      varSum += d * d;
    }
    const std = Math.max(1e-4, Math.sqrt(varSum / denomVar));
    for (let t = 0; t < T; t++) {
      const z = Math.max(-4.1, Math.min(4.1, (feat[t * AUDIO_SPEC_DIM + c] - mean) / std));
      specInt8[t * AUDIO_SPEC_DIM + c] = Math.max(-127, Math.min(127, Math.round(z * SPEC_INT8_SCALE)));
    }
  }

  return { specInt8, nFrames: T };
}

/** Exact port of `sample_spec_3tap_int8` + `1 / SPEC_INT8_SCALE` dequantization. */
export function sampleSpec3TapFloat(
  specInt8: Int8Array,
  nFrames: number,
  durationMs: number,
  slotTimeMs: Float32Array,
): Float32Array {
  const nSlots = slotTimeMs.length;
  const out = new Float32Array(nSlots * AUDIO_SPEC_DIM);
  const fps = nFrames / Math.max(1e-3, durationMs / 1000.0);
  const invScale = 1.0 / SPEC_INT8_SCALE;

  for (let s = 0; s < nSlots; s++) {
    const center = Math.round((slotTimeMs[s] / 1000.0) * fps);
    const c0 = Math.max(0, Math.min(nFrames - 1, center)) * AUDIO_SPEC_DIM;
    const cm = Math.max(0, Math.min(nFrames - 1, center - 1)) * AUDIO_SPEC_DIM;
    const cp = Math.max(0, Math.min(nFrames - 1, center + 1)) * AUDIO_SPEC_DIM;
    const dst = s * AUDIO_SPEC_DIM;
    for (let d = 0; d < AUDIO_SPEC_DIM; d++) {
      const blended = (2 * specInt8[c0 + d] + specInt8[cm + d] + specInt8[cp + d] + 2) >> 2;
      const clamped = blended < -127 ? -127 : blended > 127 ? 127 : blended;
      out[dst + d] = clamped * invScale;
    }
  }
  return out;
}

// ---------- Stage-0 Auto-Timing (2 ms onset envelope + autocorrelation + phase fold) ----------

function computeOnsetEnvelope2ms(mono: Float32Array, sampleRate: number): { flux: Float32Array; hopMs: number } {
  const hop = Math.max(1, Math.round((sampleRate * 2.0) / 1000.0));
  const hopMs = (1000.0 * hop) / sampleRate;
  const { mag, nFreqs, nFrames } = stftMagnitude(mono, hop);
  if (nFrames < 4) return { flux: new Float32Array(1), hopMs };

  const weights = new Float32Array(nFreqs);
  let wSum = 0;
  const df = (sampleRate / 2.0) / (nFreqs - 1);
  for (let f = 0; f < nFreqs; f++) {
    const hz = f * df;
    const w = hz >= 40 && hz <= 200 ? 2.2 : hz >= 1500 && hz <= 8000 ? 1.6 : 1.0;
    weights[f] = w;
    wSum += w;
  }

  const raw = new Float32Array(nFrames - 1);
  for (let f = 0; f < nFreqs; f++) {
    const w = weights[f] / wSum;
    const row = f * nFrames;
    let prev = Math.log1p(10.0 * mag[row]);
    for (let t = 1; t < nFrames; t++) {
      const cur = Math.log1p(10.0 * mag[row + t]);
      const d = cur - prev;
      if (d > 0) raw[t - 1] += d * w;
      prev = cur;
    }
  }

  // Adaptive local mean subtraction (80 ms window)
  const k = Math.max(5, Math.round(80.0 / hopMs));
  const half = k >> 1;
  const flux = new Float32Array(raw.length);
  const prefix = new Float64Array(raw.length + 1);
  for (let i = 0; i < raw.length; i++) prefix[i + 1] = prefix[i] + raw[i];
  for (let i = 0; i < raw.length; i++) {
    const lo = Math.max(0, i - half);
    const hi = Math.min(raw.length, i + half + 1);
    const localMean = (prefix[hi] - prefix[lo]) / k;
    flux[i] = Math.max(0, raw[i] - 0.85 * localMean);
  }

  // Normalize by 95th percentile
  const sorted = Float32Array.from(flux).sort();
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(0.95 * sorted.length))];
  if (p95 > 1e-6) {
    for (let i = 0; i < flux.length; i++) flux[i] /= p95;
  }
  return { flux, hopMs };
}

function phaseFoldScore(
  flux: Float32Array,
  hopMs: number,
  i0: number,
  i1: number,
  mpb: number,
  anchorPhaseMs?: number,
): { score: number; phiMs: number } {
  const nBins = Math.max(50, Math.round(mpb));
  const hist = new Float64Array(nBins);
  const scale = nBins / mpb;
  for (let i = i0; i < i1; i++) {
    const f = flux[i];
    if (f <= 0) continue;
    const t = (i + 0.5) * hopMs;
    const bin = Math.min(nBins - 1, Math.floor((t % mpb) * scale));
    hist[bin] += f;
  }

  const kern = [0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.25, 0.15];
  const kSum = kern.reduce((a, b) => a + b, 0);
  const pad = 5;
  const smooth = new Float64Array(nBins);
  let meanE = 0;
  for (let b = 0; b < nBins; b++) {
    let acc = 0;
    for (let j = -pad; j <= pad; j++) {
      acc += hist[(b + j + nBins) % nBins] * kern[j + pad];
    }
    smooth[b] = acc / kSum;
    meanE += smooth[b];
  }
  meanE = meanE / nBins + 1e-6;

  const halfShift = nBins >> 1;
  let bestBin = 0;
  let bestVal = -1e18;
  const anchorBin = anchorPhaseMs !== undefined ? Math.round((((anchorPhaseMs % mpb) + mpb) % mpb) * scale) % nBins : -1;
  const maxDev = Math.round(nBins * 0.35);

  for (let b = 0; b < nBins; b++) {
    if (anchorBin >= 0) {
      const dist = Math.min(Math.abs(b - anchorBin), nBins - Math.abs(b - anchorBin));
      if (dist > maxDev) continue;
    }
    const comb = smooth[b] + 0.35 * smooth[(b + halfShift) % nBins];
    if (comb > bestVal) {
      bestVal = comb;
      bestBin = b;
    }
  }

  const y0 = smooth[(bestBin - 1 + nBins) % nBins];
  const y1 = smooth[bestBin];
  const y2 = smooth[(bestBin + 1) % nBins];
  const denom = y0 - 2 * y1 + y2;
  const frac = Math.abs(denom) > 1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / denom)) : 0;
  const phiMs = (((bestBin + frac) % nBins + nBins) % nBins) * (mpb / nBins);
  return { score: bestVal / meanE, phiMs };
}

function osuTempoPrior(bpm: number): number {
  if (bpm >= 115 && bpm <= 210) return 1.0;
  if ((bpm >= 95 && bpm < 115) || (bpm > 210 && bpm <= 235)) return 0.91;
  if ((bpm >= 75 && bpm < 95) || (bpm > 235 && bpm <= 265)) return 0.8;
  return 0.68;
}

function alignDownbeat(
  flux: Float32Array,
  hopMs: number,
  bpm: number,
  beatOffMs: number,
  tLoMs: number,
  tHiMs: number,
  meter: number,
): number {
  const mpb = 60000.0 / bpm;
  let base = beatOffMs + Math.ceil((Math.max(0, tLoMs - mpb * 0.5) - beatOffMs) / mpb) * mpb;
  while (base < 0) base += mpb;
  if (meter <= 1 || flux.length < 100) return base;

  const halfWin = Math.max(1, Math.round(12.0 / hopMs));
  let bestK = 0;
  let bestScore = -1;
  for (let k = 0; k < meter; k++) {
    const start = base + k * mpb;
    const nBars = Math.max(1, Math.floor((tHiMs - start) / (meter * mpb)));
    let total = 0;
    for (let bar = 0; bar < nBars; bar++) {
      const c = Math.round((start + bar * meter * mpb) / hopMs);
      const lo = Math.max(0, c - halfWin);
      const hi = Math.min(flux.length, c + halfWin + 1);
      let mx = 0;
      for (let i = lo; i < hi; i++) if (flux[i] > mx) mx = flux[i];
      total += mx;
    }
    const sc = total / nBars;
    if (sc > bestScore) {
      bestScore = sc;
      bestK = k;
    }
  }
  let aligned = base + bestK * mpb;
  const barMs = mpb * meter;
  if (aligned > barMs) {
    const nBack = Math.floor((aligned - Math.max(0, tLoMs - mpb)) / barMs);
    if (nBack > 0 && aligned - nBack * barMs >= 0) aligned -= nBack * barMs;
  }
  return aligned;
}

/** Auto-detect BPM & sub-ms phase-locked downbeat redline from stereo audio (or lock manual BPM). */
export function detectAudioRedlines(
  left: Float32Array,
  right: Float32Array,
  sampleRate = SPEC_SAMPLE_RATE,
  options?: { readonly bpm?: number | null; readonly offsetMs?: number | null; readonly meter?: number },
): Redline[] {
  const meter = Math.max(1, Math.round(options?.meter ?? 4));
  const n = Math.min(left.length, right.length);
  const mono = new Float32Array(n);
  for (let i = 0; i < n; i++) mono[i] = 0.5 * (left[i] + right[i]);

  if (options?.bpm && options.bpm > 0 && options.offsetMs != null && Number.isFinite(options.offsetMs)) {
    return [[options.offsetMs, 60000.0 / options.bpm, meter]];
  }

  const { flux, hopMs } = computeOnsetEnvelope2ms(mono, sampleRate);
  const durMs = flux.length * hopMs;
  // Active bounds
  let tLo = 0;
  let tHi = durMs;
  let firstNz = -1;
  let lastNz = -1;
  for (let i = 0; i < flux.length; i++) {
    if (flux[i] >= 0.12) {
      if (firstNz < 0) firstNz = i;
      lastNz = i;
    }
  }
  if (firstNz >= 0 && (lastNz - firstNz) * hopMs >= 4000) {
    tLo = firstNz * hopMs;
    tHi = (lastNz + 1) * hopMs;
  }
  const i0 = Math.max(0, Math.floor(tLo / hopMs));
  const i1 = Math.min(flux.length, Math.ceil(tHi / hopMs));
  const attackShift = -2.0;

  if (options?.bpm && options.bpm > 0) {
    const bpm = options.bpm;
    const mpb = 60000.0 / bpm;
    const { phiMs } = phaseFoldScore(flux, hopMs, i0, i1, mpb);
    const phiUse = (((phiMs + attackShift) % mpb) + mpb) % mpb;
    const aligned = alignDownbeat(flux, hopMs, bpm, phiUse, tLo, tHi, meter);
    return [[aligned, mpb, meter]];
  }

  // Downsample 2 ms flux -> 10 ms bins for fast autocorrelation tempo discovery across [75, 240] BPM
  const ds = 5;
  const nDs = Math.floor((i1 - i0) / ds);
  const env = new Float32Array(nDs);
  for (let j = 0; j < nDs; j++) {
    let s = 0;
    for (let u = 0; u < ds; u++) s += flux[i0 + j * ds + u];
    env[j] = s / ds;
  }
  const dsMs = hopMs * ds;
  const minLag = Math.max(10, Math.floor(60000 / 245 / dsMs));
  const maxLag = Math.min(nDs >> 1, Math.ceil(60000 / 70 / dsMs));
  const lagScores: Array<{ bpm: number; ac: number }> = [];
  for (let lag = minLag; lag <= maxLag; lag++) {
    let acc = 0;
    const cnt = nDs - lag;
    for (let j = 0; j < cnt; j++) acc += env[j] * env[j + lag];
    const bpm = 60000.0 / (lag * dsMs);
    lagScores.push({ bpm, ac: acc / Math.max(1, cnt) });
  }
  lagScores.sort((a, b) => b.ac - a.ac);

  const cands: number[] = [];
  for (const item of lagScores.slice(0, 40)) {
    for (const mult of [0.5, 1.0, 2.0]) {
      const b = item.bpm * mult;
      if (b >= 75 && b <= 245 && cands.every((e) => Math.abs(e - b) > 2.5)) {
        cands.push(b);
      }
    }
    if (cands.length >= 10) break;
  }
  if (cands.length === 0) cands.push(120, 150, 175);

  // Coarse + fine 2 ms phase folding across candidates
  let bestObj = -1;
  let bestBpm = 140;
  let bestPhi = 0;
  for (const cand of cands) {
    let cBestSc = -1;
    let cBestBpm = cand;
    let cBestPhi = 0;
    const lo = Math.max(60, cand - 3.0);
    const hi = Math.min(260, cand + 3.0);
    for (let b = lo; b <= hi + 1e-6; b += 0.1) {
      const { score, phiMs } = phaseFoldScore(flux, hopMs, i0, i1, 60000.0 / b);
      if (score > cBestSc) {
        cBestSc = score;
        cBestBpm = b;
        cBestPhi = phiMs;
      }
    }
    for (let b = Math.max(60, cBestBpm - 0.15); b <= Math.min(260, cBestBpm + 0.15) + 1e-6; b += 0.01) {
      const { score, phiMs } = phaseFoldScore(flux, hopMs, i0, i1, 60000.0 / b);
      if (score > cBestSc) {
        cBestSc = score;
        cBestBpm = b;
        cBestPhi = phiMs;
      }
    }
    // Studio click-track integer/.5 BPM snap
    for (const [step, maxD, keep] of [[1.0, 0.12, 0.96], [0.5, 0.06, 0.985]] as const) {
      const snapped = Math.round(cBestBpm / step) * step;
      if (Math.abs(snapped - cBestBpm) <= maxD) {
        const { score, phiMs } = phaseFoldScore(flux, hopMs, i0, i1, 60000.0 / snapped);
        if (score >= cBestSc * keep) {
          cBestBpm = snapped;
          cBestPhi = phiMs;
          cBestSc = score;
          break;
        }
      }
    }
    const obj = cBestSc * osuTempoPrior(cBestBpm);
    if (obj > bestObj) {
      bestObj = obj;
      bestBpm = cBestBpm;
      bestPhi = cBestPhi;
    }
  }

  const mpb = 60000.0 / bestBpm;
  const phiUse = (((bestPhi + attackShift) % mpb) + mpb) % mpb;
  const aligned = alignDownbeat(flux, hopMs, bestBpm, phiUse, tLo, tHi, meter);
  return [[aligned, mpb, meter]];
}

// ---------- Parse optional reference .osu / .osz timing & metadata ----------

export function parseOsuTimingAndMeta(osuText: string): ReferenceBeatmapInfo {
  const clean = osuText.replace(/^\uFEFF/, "").replace(/\r\n/g, "\n");
  let section = "";
  let title = "";
  let artist = "";
  const redlines: Redline[] = [];
  const allTps: TimingTableEntry[] = [];

  for (const rawLine of clean.split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("//")) continue;
    if (line.startsWith("[") && line.endsWith("]")) {
      section = line.slice(1, -1);
      continue;
    }
    if (section === "Metadata") {
      const idx = line.indexOf(":");
      if (idx > 0) {
        const k = line.slice(0, idx).trim();
        const v = line.slice(idx + 1).trim();
        if (k === "Title" && !title) title = v;
        if (k === "Artist" && !artist) artist = v;
      }
    } else if (section === "TimingPoints") {
      const parts = line.split(",");
      if (parts.length < 2) continue;
      const off = Number(parts[0]);
      const val = Number(parts[1]);
      const meter = parts.length >= 3 ? Math.max(1, Math.round(Number(parts[2]) || 4)) : 4;
      const uninherited = parts.length < 7 ? val > 0 : parts[6].trim() === "1";
      const effects = parts.length >= 8 ? Math.round(Number(parts[7]) || 0) : 0;
      const kiai = (effects & 1) !== 0;
      if (!Number.isFinite(off) || !Number.isFinite(val)) continue;
      allTps.push([off, val, uninherited, kiai]);
      if (uninherited && val > 0) {
        redlines.push([off, val, meter]);
      }
    }
  }
  redlines.sort((a, b) => a[0] - b[0]);
  allTps.sort((a, b) => a[0] - b[0]);
  return { redlines, allTps, title, artist };
}

export function parseReferenceFile(fileName: string, bytes: Uint8Array): ReferenceBeatmapInfo {
  if (fileName.toLowerCase().endsWith(".osz")) {
    const entries = unzipSync(bytes);
    const osuKey = Object.keys(entries)
      .filter((k) => k.toLowerCase().endsWith(".osu"))
      .sort()[0];
    if (!osuKey) throw new Error("No .osu file found inside the uploaded .osz archive.");
    return parseOsuTimingAndMeta(strFromU8(entries[osuKey]));
  }
  return parseOsuTimingAndMeta(new TextDecoder("utf-8").decode(bytes));
}
