/** Beat-grid builder, polar-flow codec, hard playfield/physics masks, and .osu / .osz serializer.
 *
 * Exact TypeScript port of `mappu/engine/schema.py`, `mappu/rhythm/grid.py`, and `mappu/placement/export.py`.
 */

import { zipSync, strToU8 } from "fflate";
import type { Redline, TimingTableEntry } from "./audioSpec.ts";

export const PLAYFIELD_W = 512.0;
export const PLAYFIELD_H = 384.0;
export const MIN_SLIDER_SCALE_PX = 16.0;

export const OBJ_CIRCLE = 0;
export const OBJ_SLIDER = 1;
export const OBJ_SPINNER = 2;

export const DELTA_MAX_GAP = 95;
export const DELTA_SKIP_48 = 96;
export const DELTA_EOS = 97;
export const DELTA_VOCAB = 98;
export const TYPE_NC_VOCAB = 6;
export const SPAN_VOCAB = 49;
export const REPEAT_VOCAB = 8;

export const SV_TABLE = new Float32Array([
  0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95,
  1.0,
  1.05, 1.1, 1.15, 1.2, 1.25, 1.33, 1.4, 1.5, 1.65, 1.8, 2.1, 2.5,
]);
export const SV_VOCAB = SV_TABLE.length; // 25
export const SV_DEFAULT_BIN = 12;

export const DIST_VOCAB = 96;
export const DIST_BIN_CENTERS = new Float32Array(DIST_VOCAB);
export const DIST_BIN_WIDTHS = new Float32Array(DIST_VOCAB);
(() => {
  DIST_BIN_CENTERS[0] = 0.0;
  for (let i = 1; i < DIST_VOCAB; i++) {
    const t = (i - 1) / (DIST_VOCAB - 2);
    DIST_BIN_CENTERS[i] = 5.0 + 455.0 * Math.pow(t, 1.45);
  }
  DIST_BIN_WIDTHS[0] = 0.0;
  DIST_BIN_WIDTHS[1] = DIST_BIN_CENTERS[2] - DIST_BIN_CENTERS[1];
  for (let i = 2; i < DIST_VOCAB - 1; i++) {
    DIST_BIN_WIDTHS[i] = 0.5 * (DIST_BIN_CENTERS[i + 1] - DIST_BIN_CENTERS[i - 1]);
  }
  DIST_BIN_WIDTHS[DIST_VOCAB - 1] = DIST_BIN_CENTERS[DIST_VOCAB - 1] - DIST_BIN_CENTERS[DIST_VOCAB - 2];
})();

export const ANGLE_VOCAB = 72;
export const SLIDER_EXIT_VOCAB = 72;
export const ANGLE_BIN_STEP = (2.0 * Math.PI) / ANGLE_VOCAB;
export const ANGLE_BIN_CENTERS = new Float32Array(ANGLE_VOCAB);
for (let i = 0; i < ANGLE_VOCAB; i++) {
  ANGLE_BIN_CENTERS[i] = (i - (ANGLE_VOCAB >> 1)) * ANGLE_BIN_STEP;
}

export const CHORD_RATIO_VOCAB = 25;
export const CHORD_RATIO_CENTERS = linspaceF32(0.16, 1.0, CHORD_RATIO_VOCAB);
export const C_ALONG_VOCAB = 21;
export const C1_ALONG_CENTERS = linspaceF32(-0.1, 0.9, C_ALONG_VOCAB);
export const C2_ALONG_CENTERS = linspaceF32(0.1, 1.1, C_ALONG_VOCAB);
export const C_PERP_VOCAB = 33;
export const C_PERP_CENTERS = linspaceF32(-0.8, 0.8, C_PERP_VOCAB);
export const C_PERP_ZERO_BIN = C_PERP_VOCAB >> 1;

export const LOOKAHEAD_OFFSETS = [-6, -3, 0, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 48] as const;
export const NUM_LOOKAHEAD = LOOKAHEAD_OFFSETS.length;

export const SLOTS_PER_BEAT = 12;
export const BEAT_SNAP_TICKS_24 = [0, 3, 4, 6, 8, 9, 12, 15, 16, 18, 20, 21] as const;
export const BEAT_SNAP_FRACS = BEAT_SNAP_TICKS_24.map((t) => t / 24.0);
export const GRID_COND_DIM = 13;

export const FOURIER_FREQS = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0] as const;
export const CURSOR_STATE_DIM = 46;

export const PREV_BOS = 0;
export const PREV_CIRCLE = 1;
export const PREV_SLIDER = 2;
export const PREV_SPINNER = 3;
export const PREV_SKIP = 4;

export interface GeneratedEvent {
  readonly objType: number;
  readonly newCombo: boolean;
  readonly timeMs: number;
  readonly endTimeMs: number;
  readonly x: number;
  readonly y: number;
  readonly pixelLength?: number;
  readonly repeats?: number;
  readonly svMult?: number;
  readonly uVec?: readonly [readonly [number, number], readonly [number, number], readonly [number, number]];
  readonly curveType?: "L" | "B";
  readonly anchors?: readonly (readonly [number, number])[];
}

function linspaceF32(lo: number, hi: number, n: number): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = lo + ((hi - lo) * i) / (n - 1);
  return out;
}

export function wrapAngle(rad: number): number {
  const twoPi = 2.0 * Math.PI;
  return ((((rad + Math.PI) % twoPi) + twoPi) % twoPi) - Math.PI;
}

export function dequantizeDist(binId: number, res = 0.0): number {
  const b = Math.max(0, Math.min(DIST_VOCAB - 1, binId));
  if (b === 0) return 0.0;
  const r = Math.max(-0.5, Math.min(0.5, res));
  return Math.max(0.0, DIST_BIN_CENTERS[b] + r * DIST_BIN_WIDTHS[b]);
}

export function dequantizeAngle(binId: number, res = 0.0): number {
  const b = ((binId % ANGLE_VOCAB) + ANGLE_VOCAB) % ANGLE_VOCAB;
  const r = Math.max(-0.5, Math.min(0.5, res));
  return wrapAngle(ANGLE_BIN_CENTERS[b] + r * ANGLE_BIN_STEP);
}

export function autoDifficultyParams(targetSr: number): {
  approachRate: number;
  overallDifficulty: number;
  hpDrainRate: number;
  sliderMultiplier: number;
} {
  const sr = Math.max(1.5, Math.min(9.5, targetSr));
  return {
    approachRate: Math.round(Math.max(6.0, Math.min(9.8, 5.2 + 0.72 * sr)) * 10) / 10,
    overallDifficulty: Math.round(Math.max(5.0, Math.min(9.5, 4.2 + 0.78 * sr)) * 10) / 10,
    hpDrainRate: Math.round(Math.max(3.5, Math.min(6.5, 3.2 + 0.36 * sr)) * 10) / 10,
    sliderMultiplier: Math.round(Math.max(1.3, Math.min(2.1, 1.15 + 0.11 * sr)) * 100) / 100,
  };
}

export function buildGlobalCond(params: {
  readonly targetSr: number;
  readonly aimSr?: number;
  readonly speedSr?: number;
  readonly circleSize: number;
  readonly approachRate: number;
  readonly overallDifficulty: number;
  readonly sliderMultiplier: number;
  readonly year: number;
}): Float32Array {
  const aim = params.aimSr ?? params.targetSr * 0.52;
  const spd = params.speedSr ?? params.targetSr * 0.48;
  const useAs = aim > 0 && spd > 0;
  return new Float32Array([
    (params.targetSr - 5.0) / 2.5,
    useAs ? (aim - 2.5) / 1.5 : 0.0,
    useAs ? (spd - 2.5) / 1.5 : 0.0,
    (params.circleSize - 4.0) / 2.0,
    (params.approachRate - 9.0) / 2.0,
    (params.overallDifficulty - 8.0) / 2.0,
    (params.sliderMultiplier - 1.4) / 0.8,
    (params.year - 2020.0) / 5.0,
    useAs ? 1.0 : 0.0,
  ]);
}

export function buildBeatGridFromRedlines(
  redlines: readonly Redline[],
  startMs: number,
  endMs: number,
  allTps?: readonly TimingTableEntry[],
): { slotTimeMs: Float32Array; beatPos: Float32Array; gridCond: Float32Array } {
  let rls: Redline[] = [...redlines]
    .map(([o, mpb, m]): Redline => [o, Math.max(30.0, mpb), Math.max(1, Math.round(m))])
    .sort((a, b) => a[0] - b[0]);
  if (rls.length === 0) rls = [[0.0, 500.0, 4]];

  const dedup: Redline[] = [rls[0]];
  for (let i = 1; i < rls.length; i++) {
    if (rls[i][0] - dedup[dedup.length - 1][0] >= 2.0) dedup.push(rls[i]);
    else dedup[dedup.length - 1] = rls[i];
  }
  rls = dedup;

  const times: number[] = [];
  const beats: number[] = [];
  const subdivs: number[] = [];
  const barFracs: number[] = [];
  const bpms: number[] = [];
  const dts: number[] = [];
  const kiais: number[] = [];

  const kiaiPts = (allTps ?? []).map(([o, , , k]) => [o, k] as const);
  let kPtr = 0;
  let curKiai = 0.0;
  let cumBeats = 0.0;
  const endLimit = endMs + 20.0;

  for (let rIdx = 0; rIdx < rls.length; rIdx++) {
    const [rOff, mpb, meter] = rls[rIdx];
    const nextOff = rIdx + 1 < rls.length ? rls[rIdx + 1][0] : endLimit;
    const secEnd = Math.min(nextOff - 0.5, endLimit);
    const bpm = 60000.0 / mpb;
    const secStart = rIdx === 0 ? startMs : Math.max(startMs, rOff);

    if (secStart >= secEnd) {
      if (rIdx + 1 < rls.length) cumBeats += Math.max(0.0, nextOff - rOff) / mpb;
      continue;
    }

    let b0 = Math.floor((secStart - rOff - 1e-4) / mpb);
    if (rIdx > 0 && b0 < 0) b0 = 0;
    const b1 = Math.ceil((secEnd - rOff + 1e-4) / mpb);

    for (let b = b0; b <= b1; b++) {
      for (let sub = 0; sub < SLOTS_PER_BEAT; sub++) {
        const bInSec = b + BEAT_SNAP_FRACS[sub];
        if (rIdx > 0 && bInSec < -1e-6) continue;
        const t = rOff + bInSec * mpb;
        if (t < secStart - 1e-4 || t > secEnd + 1e-4) continue;
        if (times.length > 0 && t <= times[times.length - 1] + 2.0) continue;
        while (kPtr < kiaiPts.length && kiaiPts[kPtr][0] <= t + 1.0) {
          curKiai = kiaiPts[kPtr][1] ? 1.0 : 0.0;
          kPtr++;
        }
        const dtHere = times.length > 0 ? t - times[times.length - 1] : mpb / 8.0;
        times.push(t);
        beats.push(cumBeats + bInSec);
        subdivs.push(sub);
        barFracs.push((((bInSec / meter) % 1.0) + 1.0) % 1.0);
        bpms.push(bpm);
        dts.push(dtHere);
        kiais.push(curKiai);
      }
    }
    if (rIdx + 1 < rls.length) cumBeats += Math.max(0.0, nextOff - rOff) / mpb;
  }

  const T = times.length;
  const slotTimeMs = Float32Array.from(times);
  const beatPos = new Float32Array(T);
  const bBase = beats[0] ?? 0;
  for (let i = 0; i < T; i++) beatPos[i] = beats[i] - bBase;

  const span = Math.max(1.0, slotTimeMs[T - 1] - slotTimeMs[0]);
  const gridCond = new Float32Array(T * GRID_COND_DIM);
  for (let i = 0; i < T; i++) {
    const sub = subdivs[i];
    const t24 = BEAT_SNAP_TICKS_24[sub];
    const bf = BEAT_SNAP_FRACS[sub];
    const barF = barFracs[i];
    const bpmC = Math.max(40.0, Math.min(360.0, bpms[i]));
    const prog = Math.max(0.0, Math.min(1.0, (slotTimeMs[i] - slotTimeMs[0]) / span));
    const o = i * GRID_COND_DIM;
    gridCond[o + 0] = Math.sin(2.0 * Math.PI * bf);
    gridCond[o + 1] = Math.cos(2.0 * Math.PI * bf);
    gridCond[o + 2] = Math.sin(2.0 * Math.PI * barF);
    gridCond[o + 3] = Math.cos(2.0 * Math.PI * barF);
    gridCond[o + 4] = (bpmC - 160.0) / 80.0;
    gridCond[o + 5] = Math.log1p(dts[i] / 50.0);
    gridCond[o + 6] = prog;
    gridCond[o + 7] = t24 === 0 ? 1.0 : 0.0;
    gridCond[o + 8] = t24 % 12 === 0 ? 1.0 : 0.0;
    gridCond[o + 9] = t24 % 6 === 0 ? 1.0 : 0.0;
    gridCond[o + 10] = t24 % 8 === 0 ? 1.0 : 0.0;
    gridCond[o + 11] = t24 % 3 === 0 ? 1.0 : 0.0;
    gridCond[o + 12] = kiais[i];
  }
  return { slotTimeMs, beatPos, gridCond };
}

export function encodeCursorState(
  ex: number,
  ey: number,
  theta: number,
  prevKind: number,
  prevOddRep = false,
  prevDistPx = 0.0,
): Float32Array {
  const out = new Float32Array(CURSOR_STATE_DIM);
  const nx = (ex - 256.0) / 256.0;
  const ny = (ey - 192.0) / 192.0;
  const ct = Math.cos(theta);
  const st = Math.sin(theta);
  const cx = 256.0 - ex;
  const cy = 192.0 - ey;

  out[0] = nx;
  out[1] = ny;
  out[2] = ct;
  out[3] = st;
  out[4] = ex / PLAYFIELD_W;
  out[5] = (PLAYFIELD_W - ex) / PLAYFIELD_W;
  out[6] = ey / PLAYFIELD_H;
  out[7] = (PLAYFIELD_H - ey) / PLAYFIELD_H;
  out[8] = (cx * ct + cy * st) / 256.0;
  out[9] = (-cx * st + cy * ct) / 256.0;
  out[10] = Math.hypot(cx, cy) / 320.0;
  out[11 + Math.max(0, Math.min(4, prevKind))] = 1.0;
  out[16] = prevOddRep ? 1.0 : 0.0;
  out[17] = Math.log1p(Math.max(0.0, prevDistPx)) / 6.0;

  for (let i = 0; i < FOURIER_FREQS.length; i++) {
    const px = nx * Math.PI * FOURIER_FREQS[i];
    const py = ny * Math.PI * FOURIER_FREQS[i];
    out[18 + i] = Math.sin(px);
    out[25 + i] = Math.cos(px);
    out[32 + i] = Math.sin(py);
    out[39 + i] = Math.cos(py);
  }
  return out;
}

export function computeValidPolarMasks(
  ex: number,
  ey: number,
  theta: number,
  dtTailMs: number,
  prevWasSlider: boolean,
  margin = 24.0,
  applyPhysics = true,
): { validDist: Uint8Array; validPair: Uint8Array } {
  const inBounds = new Uint8Array(DIST_VOCAB * ANGLE_VOCAB);
  const valid = new Uint8Array(DIST_VOCAB * ANGLE_VOCAB);
  const dt = Math.max(1.0, dtTailMs);
  const sliderCap = prevWasSlider && dt <= 115.0 ? Math.min(155.0, 1.55 * dt) : 1e9;
  const fastCap = dt <= 230.0 ? 325.0 : 1e9;
  const checkAcute = applyPhysics && dt <= 120.0;
  const cursorInPlayfield = ex >= 4.0 && ex <= PLAYFIELD_W - 4.0 && ey >= 4.0 && ey <= PLAYFIELD_H - 4.0;

  let anyValid = 0;
  let anyInBounds = 0;
  for (let d = 0; d < DIST_VOCAB; d++) {
    const dist = DIST_BIN_CENTERS[d];
    const row = d * ANGLE_VOCAB;
    for (let a = 0; a < ANGLE_VOCAB; a++) {
      let okB: number;
      if (d === 0 && cursorInPlayfield) {
        okB = 1;
      } else {
        const ang = theta + ANGLE_BIN_CENTERS[a];
        const hx = ex + dist * Math.cos(ang);
        const hy = ey + dist * Math.sin(ang);
        okB = hx >= margin && hx <= PLAYFIELD_W - margin && hy >= margin && hy <= PLAYFIELD_H - margin ? 1 : 0;
      }
      inBounds[row + a] = okB;
      anyInBounds |= okB;

      let ok = okB;
      if (ok && applyPhysics) {
        if (dist > sliderCap || dist > fastCap) ok = 0;
        if (ok && checkAcute && dist >= 28.0 && Math.abs((ANGLE_BIN_CENTERS[a] * 180) / Math.PI) >= 145.0) {
          ok = 0;
        }
      }
      valid[row + a] = ok;
      anyValid |= ok;
    }
  }

  const chosen = anyValid ? valid : anyInBounds ? inBounds : (() => {
    const fb = new Uint8Array(DIST_VOCAB * ANGLE_VOCAB);
    fb.fill(1, 0, ANGLE_VOCAB);
    return fb;
  })();

  const validDist = new Uint8Array(DIST_VOCAB);
  for (let d = 0; d < DIST_VOCAB; d++) {
    const row = d * ANGLE_VOCAB;
    for (let a = 0; a < ANGLE_VOCAB; a++) {
      if (chosen[row + a]) {
        validDist[d] = 1;
        break;
      }
    }
  }
  return { validDist, validPair: chosen };
}

export function computeValidSliderExitMask(
  hx: number,
  hy: number,
  thetaIn: number,
  pixelLength: number,
  margin = 12.0,
): Uint8Array {
  const valid = new Uint8Array(SLIDER_EXIT_VOCAB);
  const checkLen = Math.max(16.0, pixelLength * 0.88);
  let any = 0;
  const distCenter = new Float32Array(SLIDER_EXIT_VOCAB);
  for (let a = 0; a < SLIDER_EXIT_VOCAB; a++) {
    const ang = thetaIn + ANGLE_BIN_CENTERS[a];
    const tx = hx + checkLen * Math.cos(ang);
    const ty = hy + checkLen * Math.sin(ang);
    distCenter[a] = Math.hypot(tx - 256.0, ty - 192.0);
    if (tx >= margin && tx <= PLAYFIELD_W - margin && ty >= margin && ty <= PLAYFIELD_H - margin) {
      valid[a] = 1;
      any = 1;
    }
  }
  if (!any) {
    const idxs = Array.from({ length: SLIDER_EXIT_VOCAB }, (_, i) => i).sort((a, b) => distCenter[a] - distCenter[b]);
    for (let i = 0; i < 8; i++) valid[idxs[i]] = 1;
  }
  return valid;
}

export function decodeSliderLocalCurve(
  thetaIn: number,
  exitAngBin: number,
  chordRatioBin: number,
  c1AlongBin: number,
  c1PerpBin: number,
  c2AlongBin: number,
  c2PerpBin: number,
): readonly [readonly [number, number], readonly [number, number], readonly [number, number]] {
  const chordAng = wrapAngle(thetaIn + dequantizeAngle(exitAngBin, 0.0));
  const ux = Math.cos(chordAng);
  const uy = Math.sin(chordAng);
  const px = -uy;
  const py = ux;

  const cr = CHORD_RATIO_CENTERS[Math.max(0, Math.min(CHORD_RATIO_VOCAB - 1, chordRatioBin))];
  const c1a = C1_ALONG_CENTERS[Math.max(0, Math.min(C_ALONG_VOCAB - 1, c1AlongBin))];
  const c1p = C_PERP_CENTERS[Math.max(0, Math.min(C_PERP_VOCAB - 1, c1PerpBin))];
  const c2a = C2_ALONG_CENTERS[Math.max(0, Math.min(C_ALONG_VOCAB - 1, c2AlongBin))];
  const c2p = C_PERP_CENTERS[Math.max(0, Math.min(C_PERP_VOCAB - 1, c2PerpBin))];

  return [
    [cr * (c1a * ux + c1p * px), cr * (c1a * uy + c1p * py)],
    [cr * (c2a * ux + c2p * px), cr * (c2a * uy + c2p * py)],
    [cr * ux, cr * uy],
  ];
}

export function advanceSliderCursor(
  hx: number,
  hy: number,
  uVec: readonly [readonly [number, number], readonly [number, number], readonly [number, number]],
  pixelLength: number,
  repeats: number,
  thetaIn: number,
): [number, number, number] {
  const scale = Math.max(pixelLength, MIN_SLIDER_SCALE_PX);
  if (repeats % 2 === 1) {
    const ex = Math.max(4.0, Math.min(PLAYFIELD_W - 4.0, hx + scale * uVec[2][0]));
    const ey = Math.max(4.0, Math.min(PLAYFIELD_H - 4.0, hy + scale * uVec[2][1]));
    let tdx = uVec[2][0] - uVec[1][0];
    let tdy = uVec[2][1] - uVec[1][1];
    if (Math.hypot(tdx, tdy) < 1e-4) {
      tdx = uVec[2][0];
      tdy = uVec[2][1];
    }
    const exitTheta = Math.hypot(tdx, tdy) > 1e-4 ? Math.atan2(tdy, tdx) : thetaIn;
    return [ex, ey, wrapAngle(exitTheta)];
  }
  let tdx = -uVec[0][0];
  let tdy = -uVec[0][1];
  if (Math.hypot(tdx, tdy) < 1e-4) {
    tdx = -uVec[2][0];
    tdy = -uVec[2][1];
  }
  const exitTheta = Math.hypot(tdx, tdy) > 1e-4 ? Math.atan2(tdy, tdx) : wrapAngle(thetaIn + Math.PI);
  return [hx, hy, wrapAngle(exitTheta)];
}

function cubicBezierLength(pts: readonly (readonly [number, number])[], steps = 24): number {
  const [p0, p1, p2, p3] = pts;
  let lx = p0[0];
  let ly = p0[1];
  let len = 0;
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    const x = mt * mt * mt * p0[0] + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t * t * t * p3[0];
    const y = mt * mt * mt * p0[1] + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t * t * t * p3[1];
    len += Math.hypot(x - lx, y - ly);
    lx = x;
    ly = y;
  }
  return len;
}

export function reconstructSliderCurve(
  hx: number,
  hy: number,
  uVec: readonly [readonly [number, number], readonly [number, number], readonly [number, number]],
  pixelLength: number,
): { curveType: "L" | "B"; anchors: Array<readonly [number, number]> } {
  const x0 = Math.max(8, Math.min(PLAYFIELD_W - 8, hx));
  const y0 = Math.max(8, Math.min(PLAYFIELD_H - 8, hy));
  const length = Math.max(1.0, pixelLength);
  const scale = Math.max(length, MIN_SLIDER_SCALE_PX);
  const p1: [number, number] = [x0 + scale * uVec[0][0], y0 + scale * uVec[0][1]];
  const p2: [number, number] = [x0 + scale * uVec[1][0], y0 + scale * uVec[1][1]];
  const p3: [number, number] = [x0 + scale * uVec[2][0], y0 + scale * uVec[2][1]];

  const dx = p3[0] - x0;
  const dy = p3[1] - y0;
  const chord = Math.hypot(dx, dy);

  const clampPt = (x: number, y: number): [number, number] => [
    Math.round(Math.max(4, Math.min(PLAYFIELD_W - 4, x))),
    Math.round(Math.max(4, Math.min(PLAYFIELD_H - 4, y))),
  ];

  // Check near-linearity
  let nearlyLinear = chord < 2.0;
  if (!nearlyLinear) {
    const ux = dx / chord;
    const uy = dy / chord;
    const d1 = Math.abs((p1[0] - x0) * -uy + (p1[1] - y0) * ux);
    const d2 = Math.abs((p2[0] - x0) * -uy + (p2[1] - y0) * ux);
    nearlyLinear = d1 < 3.0 && d2 < 3.0;
  }

  if (nearlyLinear) {
    let vx = chord > 1e-3 ? dx / chord : (256 - x0) / Math.max(1, Math.hypot(256 - x0, 192 - y0));
    let vy = chord > 1e-3 ? dy / chord : (192 - y0) / Math.max(1, Math.hypot(256 - x0, 192 - y0));
    if (x0 + vx * length < 8 || x0 + vx * length > PLAYFIELD_W - 8) vx = -vx;
    if (y0 + vy * length < 8 || y0 + vy * length > PLAYFIELD_H - 8) vy = -vy;
    const end = clampPt(x0 + vx * length, y0 + vy * length);
    return { curveType: "L", anchors: [end] };
  }

  // Solve cubic Bezier interpolating p1 at t=1/3 and p2 at t=2/3
  const c1x = (-5 * x0 + 18 * p1[0] - 9 * p2[0] + 2 * p3[0]) / 6;
  const c1y = (-5 * y0 + 18 * p1[1] - 9 * p2[1] + 2 * p3[1]) / 6;
  const c2x = (2 * x0 - 9 * p1[0] + 18 * p2[0] - 5 * p3[0]) / 6;
  const c2y = (2 * y0 - 9 * p1[1] + 18 * p2[1] - 5 * p3[1]) / 6;
  const maxDev = Math.max(Math.hypot(c1x - x0, c1y - y0), Math.hypot(c2x - x0, c2y - y0));
  let ctrl: [number, number][] =
    Number.isFinite(maxDev) && maxDev <= Math.max(1.6 * length, 240.0)
      ? [[x0, y0], [c1x, c1y], [c2x, c2y], p3]
      : [[x0, y0], p1, p2, p3];

  const curLen = cubicBezierLength(ctrl);
  if (curLen > 1e-3) {
    const ratio = Math.max(0.45, Math.min(2.2, length / curLen));
    ctrl = ctrl.map(([cx, cy]) => [x0 + (cx - x0) * ratio, y0 + (cy - y0) * ratio]);
  }
  return {
    curveType: "B",
    anchors: [clampPt(ctrl[1][0], ctrl[1][1]), clampPt(ctrl[2][0], ctrl[2][1]), clampPt(ctrl[3][0], ctrl[3][1])],
  };
}

export interface DecodeOsuOptions {
  readonly title: string;
  readonly artist: string;
  readonly creator?: string;
  readonly version: string;
  readonly audioFilename: string;
  readonly circleSize: number;
  readonly approachRate: number;
  readonly overallDifficulty: number;
  readonly hpDrainRate: number;
  readonly sliderMultiplier: number;
}

export function decodeToOsu(
  slotTimeMs: Float32Array,
  redlines: readonly Redline[],
  events: readonly GeneratedEvent[],
  opts: DecodeOsuOptions,
): { osuText: string; resolvedEvents: GeneratedEvent[] } {
  const sm = Math.max(0.4, opts.sliderMultiplier);
  const smWritten = Number(sm.toFixed(2));
  const sortedRed = [...redlines].sort((a, b) => a[0] - b[0]);

  const tpEntries: Array<[number, number, string]> = sortedRed.map(([off, mpb, meter]) => [
    off,
    0,
    `${off.toFixed(3)},${mpb.toFixed(10)},${meter},2,0,70,1,0`,
  ]);

  const evTimes: number[] = [];
  let prevT = -1e9;
  for (const ev of events) {
    let ti = Math.round(ev.timeMs);
    for (const [off] of sortedRed) {
      if (ti < off && off <= ti + 1.0 && Math.abs(ev.timeMs - off) <= 1.0) {
        ti = Math.ceil(off);
        break;
      }
    }
    if (ti <= prevT) ti = prevT + 1;
    evTimes.push(ti);
    prevT = ti;
  }

  const hitLines: string[] = [];
  const resolvedEvents: GeneratedEvent[] = [];
  const breaks: Array<[number, number]> = [];
  let redIdx = 0;
  let curMpb = sortedRed[0]?.[1] ?? 500.0;
  let curSv = 1.0;
  let prevEnd = -1e9;
  const arPreempt = opts.approachRate < 5 ? 1200 + (600 * (5 - opts.approachRate)) / 5 : 1200 - (750 * (opts.approachRate - 5)) / 5;

  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    const tMs = evTimes[i];
    const nextT = i + 1 < evTimes.length ? evTimes[i + 1] : null;
    const nc = ev.newCombo ? 4 : 0;

    while (redIdx < sortedRed.length && sortedRed[redIdx][0] <= tMs + 1e-6) {
      curMpb = sortedRed[redIdx][1];
      curSv = 1.0;
      redIdx++;
    }

    if (prevEnd > 0 && tMs - prevEnd >= 5000) {
      const bStart = Math.round(prevEnd + 200);
      const bEnd = Math.round(tMs - Math.max(650, arPreempt));
      if (bEnd - bStart >= 650) breaks.push([bStart, bEnd]);
    }

    if (ev.objType === OBJ_CIRCLE) {
      const x = Math.round(Math.max(8, Math.min(PLAYFIELD_W - 8, ev.x)));
      const y = Math.round(Math.max(8, Math.min(PLAYFIELD_H - 8, ev.y)));
      hitLines.push(`${x},${y},${tMs},${1 | nc},0,0:0:0:0:`);
      resolvedEvents.push({ ...ev, timeMs: tMs, endTimeMs: tMs, x, y });
      prevEnd = Math.max(prevEnd, tMs);
    } else if (ev.objType === OBJ_SLIDER) {
      const hx = Math.max(8, Math.min(PLAYFIELD_W - 8, ev.x));
      const hy = Math.max(8, Math.min(PLAYFIELD_H - 8, ev.y));
      let pl = Math.max(16.0, ev.pixelLength ?? 64.0);
      let rep = Math.max(1, ev.repeats ?? 1);
      const svMult = Math.max(0.25, Math.min(4.0, ev.svMult ?? 1.0));
      let dur = (pl * rep * curMpb) / (100.0 * smWritten * svMult);

      if (nextT !== null && tMs + dur > nextT - 4.0) {
        const avail = nextT - tMs - 10.0;
        if (avail < 25.0) {
          const x = Math.round(hx);
          const y = Math.round(hy);
          hitLines.push(`${x},${y},${tMs},${1 | nc},0,0:0:0:0:`);
          resolvedEvents.push({ objType: OBJ_CIRCLE, newCombo: ev.newCombo, timeMs: tMs, endTimeMs: tMs, x, y });
          prevEnd = Math.max(prevEnd, tMs);
          continue;
        }
        while (rep > 1 && (pl * rep * curMpb) / (100.0 * smWritten * svMult) > avail) rep--;
        const maxPl = (avail * 100.0 * smWritten * svMult) / (rep * curMpb);
        if (maxPl < 16.0) {
          const x = Math.round(hx);
          const y = Math.round(hy);
          hitLines.push(`${x},${y},${tMs},${1 | nc},0,0:0:0:0:`);
          resolvedEvents.push({ objType: OBJ_CIRCLE, newCombo: ev.newCombo, timeMs: tMs, endTimeMs: tMs, x, y });
          prevEnd = Math.max(prevEnd, tMs);
          continue;
        }
        pl = Math.min(pl, maxPl);
        dur = (pl * rep * curMpb) / (100.0 * smWritten * svMult);
      }

      if (Math.abs(svMult - curSv) > 1e-3) {
        tpEntries.push([tMs, 1, `${tMs},${(-100.0 / svMult).toFixed(10)},4,2,0,70,0,0`]);
        curSv = svMult;
      }

      const { curveType, anchors } = reconstructSliderCurve(
        hx,
        hy,
        ev.uVec ?? [[0.33, 0], [0.66, 0], [1, 0]],
        pl,
      );
      const anchorStr = anchors.map(([ax, ay]) => `${ax}:${ay}`).join("|");
      hitLines.push(`${Math.round(hx)},${Math.round(hy)},${tMs},${2 | nc},0,${curveType}|${anchorStr},${rep},${pl.toFixed(2)}`);
      resolvedEvents.push({
        ...ev,
        timeMs: tMs,
        endTimeMs: tMs + dur,
        x: Math.round(hx),
        y: Math.round(hy),
        pixelLength: pl,
        repeats: rep,
        svMult,
        curveType,
        anchors,
      });
      prevEnd = Math.max(prevEnd, tMs + dur);
    } else {
      let endMs = Math.max(tMs + 400, Math.round(ev.endTimeMs));
      if (nextT !== null) endMs = Math.min(endMs, nextT - 80);
      if (endMs < tMs + 250) {
        hitLines.push(`256,192,${tMs},${1 | nc},0,0:0:0:0:`);
        resolvedEvents.push({ objType: OBJ_CIRCLE, newCombo: ev.newCombo, timeMs: tMs, endTimeMs: tMs, x: 256, y: 192 });
        prevEnd = Math.max(prevEnd, tMs);
      } else {
        hitLines.push(`256,192,${tMs},${8 | nc},0,${endMs},0:0:0:0:`);
        resolvedEvents.push({ objType: OBJ_SPINNER, newCombo: ev.newCombo, timeMs: tMs, endTimeMs: endMs, x: 256, y: 192 });
        prevEnd = Math.max(prevEnd, endMs);
      }
    }
  }

  tpEntries.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const previewMs = slotTimeMs.length > 0 ? Math.round(slotTimeMs[Math.floor(slotTimeMs.length / 3)]) : -1;
  const breakLines = breaks.map(([s, e]) => `2,${s},${e}`);

  const osuText = [
    "osu file format v14",
    "",
    "[General]",
    `AudioFilename: ${opts.audioFilename}`,
    "AudioLeadIn: 0",
    `PreviewTime: ${previewMs}`,
    "Countdown: 0",
    "SampleSet: Normal",
    "StackLeniency: 0.7",
    "Mode: 0",
    "LetterboxInBreaks: 0",
    "WidescreenStoryboard: 1",
    "",
    "[Editor]",
    "DistanceSpacing: 1.0",
    "BeatDivisor: 4",
    "GridSize: 4",
    "TimelineZoom: 2.0",
    "",
    "[Metadata]",
    `Title:${opts.title}`,
    `TitleUnicode:${opts.title}`,
    `Artist:${opts.artist}`,
    `ArtistUnicode:${opts.artist}`,
    `Creator:${opts.creator ?? "Mappu"}`,
    `Version:${opts.version}`,
    "Source:",
    "Tags:mappu polar-flow beat-grid",
    "",
    "[Difficulty]",
    `HPDrainRate:${opts.hpDrainRate.toFixed(1)}`,
    `CircleSize:${opts.circleSize.toFixed(1)}`,
    `OverallDifficulty:${opts.overallDifficulty.toFixed(1)}`,
    `ApproachRate:${opts.approachRate.toFixed(1)}`,
    `SliderMultiplier:${sm.toFixed(2)}`,
    "SliderTickRate:1.0",
    "",
    "[Events]",
    "//Background and Video events",
    "//Break Periods",
    ...breakLines,
    "",
    "[TimingPoints]",
    ...tpEntries.map(([, , line]) => line),
    "",
    "[HitObjects]",
    ...hitLines,
    "",
  ].join("\n");

  return { osuText, resolvedEvents };
}

export function computeConsecOverlapRatio(events: readonly GeneratedEvent[], circleSize: number): number {
  const radius = 54.4 - 4.48 * circleSize;
  const thresh = 2 * radius * 0.5;
  let total = 0;
  let overlaps = 0;
  for (let i = 1; i < events.length; i++) {
    const a = events[i - 1];
    const b = events[i];
    if (a.objType === OBJ_SPINNER || b.objType === OBJ_SPINNER) continue;
    total++;
    const ax = a.objType === OBJ_SLIDER && a.anchors?.length && (a.repeats ?? 1) % 2 === 1
      ? a.anchors[a.anchors.length - 1][0]
      : a.x;
    const ay = a.objType === OBJ_SLIDER && a.anchors?.length && (a.repeats ?? 1) % 2 === 1
      ? a.anchors[a.anchors.length - 1][1]
      : a.y;
    const d = Math.hypot(b.x - ax, b.y - ay);
    if (d > 2.0 && d < thresh) overlaps++;
  }
  return total > 0 ? overlaps / total : 0;
}

export function buildOszBytes(
  osuText: string,
  osuFilename: string,
  audioBytes: Uint8Array,
  audioFilename: string,
): Uint8Array {
  return zipSync(
    {
      [osuFilename]: [strToU8(osuText), { level: 6 }],
      [audioFilename]: [audioBytes, { level: 0 }],
    },
    { level: 0 },
  );
}
