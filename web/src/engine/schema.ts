/** Beat-grid builder, token tables, and .osu / .osz serializer.
 *
 * All physics masks, cursor-state encoding, slider curve decoding/reconstruction,
 * and Best-of-K scoring delegate directly to the unified Blood WASM core (`BloodCore`),
 * sharing one implementation with Python (`rosu-pp/rosu-pp-blood/mappu_core.blood`).
 */

import { zipSync, strToU8 } from "fflate";
import type { Redline, TimingTableEntry } from "./audioSpec.ts";
import type { BloodCore } from "./rosuWasm.ts";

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
export const SV_VOCAB = SV_TABLE.length;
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
export const C_PERP_VOCAB = 33;
export const C_PERP_ZERO_BIN = C_PERP_VOCAB >> 1;

export const LOOKAHEAD_OFFSETS = [-6, -3, 0, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 48] as const;
export const NUM_LOOKAHEAD = LOOKAHEAD_OFFSETS.length;

export const SLOTS_PER_BEAT = 12;
export const BEAT_SNAP_TICKS_24 = [0, 3, 4, 6, 8, 9, 12, 15, 16, 18, 20, 21] as const;
export const BEAT_SNAP_FRACS = BEAT_SNAP_TICKS_24.map((t) => t / 24.0);
export const GRID_COND_DIM = 13;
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
  core: BloodCore,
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
  const arPreempt =
    opts.approachRate < 5
      ? 1200 + (600 * (5 - opts.approachRate)) / 5
      : 1200 - (750 * (opts.approachRate - 5)) / 5;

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
          resolvedEvents.push({
            objType: OBJ_CIRCLE,
            newCombo: ev.newCombo,
            timeMs: tMs,
            endTimeMs: tMs,
            x,
            y,
          });
          prevEnd = Math.max(prevEnd, tMs);
          continue;
        }
        while (rep > 1 && (pl * rep * curMpb) / (100.0 * smWritten * svMult) > avail) rep--;
        const maxPl = (avail * 100.0 * smWritten * svMult) / (rep * curMpb);
        if (maxPl < 16.0) {
          const x = Math.round(hx);
          const y = Math.round(hy);
          hitLines.push(`${x},${y},${tMs},${1 | nc},0,0:0:0:0:`);
          resolvedEvents.push({
            objType: OBJ_CIRCLE,
            newCombo: ev.newCombo,
            timeMs: tMs,
            endTimeMs: tMs,
            x,
            y,
          });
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

      const { curveType, anchors } = core.reconstructSliderCurve(
        hx,
        hy,
        ev.uVec ?? [[0.33, 0], [0.66, 0], [1, 0]],
        pl,
      );
      const rx = Math.round(hx);
      const ry = Math.round(hy);
      const anchorStr = anchors.map(([ax, ay]) => `${ax}:${ay}`).join("|");
      hitLines.push(`${rx},${ry},${tMs},${2 | nc},0,${curveType}|${anchorStr},${rep},${pl.toFixed(2)}`);
      resolvedEvents.push({
        ...ev,
        timeMs: tMs,
        endTimeMs: tMs + dur,
        x: rx,
        y: ry,
        pixelLength: pl,
        repeats: rep,
        svMult,
        curveType,
        // Include head point first for direct playfield Bezier/Linear evaluation
        anchors: [[rx, ry], ...anchors],
      });
      prevEnd = Math.max(prevEnd, tMs + dur);
    } else {
      let endMs = Math.max(tMs + 400, Math.round(ev.endTimeMs));
      if (nextT !== null) endMs = Math.min(endMs, nextT - 80);
      if (endMs < tMs + 250) {
        hitLines.push(`256,192,${tMs},${1 | nc},0,0:0:0:0:`);
        resolvedEvents.push({
          objType: OBJ_CIRCLE,
          newCombo: ev.newCombo,
          timeMs: tMs,
          endTimeMs: tMs,
          x: 256,
          y: 192,
        });
        prevEnd = Math.max(prevEnd, tMs);
      } else {
        hitLines.push(`256,192,${tMs},${8 | nc},0,${endMs},0:0:0:0:`);
        resolvedEvents.push({
          objType: OBJ_SPINNER,
          newCombo: ev.newCombo,
          timeMs: tMs,
          endTimeMs: endMs,
          x: 256,
          y: 192,
        });
        prevEnd = Math.max(prevEnd, endMs);
      }
    }
  }

  tpEntries.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const previewMs =
    slotTimeMs.length > 0 ? Math.round(slotTimeMs[Math.floor(slotTimeMs.length / 3)]) : -1;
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
