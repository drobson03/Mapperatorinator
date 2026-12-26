/** Node unit & parity tests for Mappu's browser engine (`tags`, `audioSpec`, `schema`, `rosuWasm`, `playfield`). */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  computeStereoHpssSpec,
  detectAudioRedlines,
  sampleSpec3TapFloat,
} from "../src/engine/audioSpec.ts";
import { rateBeatmapWithExports } from "../src/engine/rosuWasm.ts";
import {
  buildBeatGridFromRedlines,
  buildGlobalCond,
  buildOszBytes,
  decodeToOsu,
  OBJ_CIRCLE,
  OBJ_SLIDER,
} from "../src/engine/schema.ts";
import { encodeTagNames, hashMapperId, STD_TAG_NAMES } from "../src/engine/tags.ts";
import { buildPlayfieldShapes } from "../src/playfield.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.resolve(__dirname, "../public/rosu_blood.wasm");

// 1. Canonical tag count & BLAKE2b mapper ID parity with Python `mappu.placement.styles`
assert.equal(STD_TAG_NAMES.length, 79);
assert.equal(hashMapperId(""), 0);
assert.equal(hashMapperId("0"), 0);
assert.equal(hashMapperId("2"), 151);
assert.equal(hashMapperId("123456"), 768);
assert.equal(hashMapperId("4504101"), 1896);
assert.equal(hashMapperId("9999999"), 3801);
const tv = encodeTagNames(["style/clean", "streams/flow aim"]);
assert.equal(tv.reduce((a, b) => a + b, 0), 2);

// 2. Stereo HPSS spectrogram bit-exact parity with PyTorch `compute_stereo_hpss_spec`
const sr = 22050;
const n = sr * 4;
const left = new Float32Array(n);
const right = new Float32Array(n);
const beatSamples = Math.round((60 / 140) * sr);
for (let i = 0; i < n; i++) {
  const t = i / sr;
  const beatPhase = (i % beatSamples) / sr;
  const kick = Math.exp(-beatPhase * 45) * Math.sin(2 * Math.PI * 110 * beatPhase);
  left[i] = 0.35 * Math.sin(2 * Math.PI * 440 * t) + 0.55 * kick;
  right[i] = 0.35 * Math.sin(2 * Math.PI * 554.37 * t) + 0.55 * kick;
}
const { specInt8, nFrames } = computeStereoHpssSpec(left, right, sr);
assert.equal(nFrames, 401);
assert.deepEqual(
  Array.from(specInt8.slice(0, 16)),
  [46, 28, 1, 127, -127, -127, -127, 127, 92, 101, 105, 106, 106, 106, 106, 106],
);
const mid = Math.floor(nFrames / 2) * 128;
assert.deepEqual(
  Array.from(specInt8.slice(mid, mid + 16)),
  [-19, -18, -9, -4, 4, 4, 4, -8, -11, -9, -8, -8, -7, -7, -7, -8],
);

// 3. Stage-0 BPM detection + beat grid + 3-tap sampling
const redlines = detectAudioRedlines(left, right, sr, { meter: 4 });
const bpm = 60000 / redlines[0][1];
assert.ok(Math.abs(bpm - 140) < 0.25, `expected ~140 BPM, got ${bpm}`);
const grid = buildBeatGridFromRedlines(redlines, redlines[0][0], 3900);
assert.ok(grid.slotTimeMs.length > 50);
const sampled = sampleSpec3TapFloat(specInt8, nFrames, 4000, grid.slotTimeMs);
assert.ok(sampled.every(Number.isFinite));

// 4. Global cond dim = 9
const gc = buildGlobalCond({
  targetSr: 5.5,
  circleSize: 4.0,
  approachRate: 9.2,
  overallDifficulty: 8.5,
  sliderMultiplier: 1.75,
  year: 2024,
});
assert.equal(gc.length, 9);

// 5. Multi-redline SV reset & Blood WASM rating + .osz archive + Canvas playfield shapes
const multiRedlines = [
  [0, 500, 4],
  [2500, 400, 4],
];
const events = [];
for (let i = 0; i < 32; i++) {
  const t = 400 + i * 200;
  if (i % 4 === 1) {
    events.push({
      objType: OBJ_SLIDER,
      newCombo: false,
      timeMs: t,
      endTimeMs: t + 180,
      x: 120 + (i % 4) * 80,
      y: 120 + (i % 3) * 60,
      pixelLength: 90,
      repeats: 1,
      svMult: 1.8,
      uVec: [
        [0.33, 0.1],
        [0.66, -0.1],
        [1.0, 0.0],
      ],
    });
  } else {
    events.push({
      objType: OBJ_CIRCLE,
      newCombo: i % 4 === 0,
      timeMs: t,
      endTimeMs: t,
      x: 100 + (i % 5) * 75,
      y: 110 + (i % 3) * 70,
    });
  }
}
const { osuText, resolvedEvents } = decodeToOsu(grid.slotTimeMs, multiRedlines, events, {
  title: "Unit Test",
  artist: "Mappu",
  creator: "Mappu",
  version: "5.5*",
  audioFilename: "audio.mp3",
  circleSize: 4.0,
  approachRate: 9.2,
  overallDifficulty: 8.5,
  hpDrainRate: 5.0,
  sliderMultiplier: 1.7,
});
assert.ok(osuText.includes("[HitObjects]"));
assert.ok(resolvedEvents.length === 32);

const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const ex = instance.exports;
if (typeof ex.__wasm_call_ctors === "function") ex.__wasm_call_ctors();
const [rating] = rateBeatmapWithExports(ex, osuText, { clockRates: [1.0], lazer: true });
assert.ok(rating.stars > 1.0 && Number.isFinite(rating.pp), `unexpected rating: ${JSON.stringify(rating)}`);
assert.ok(rating.maxCombo >= 32);

const oszBytes = buildOszBytes(osuText, "test.osu", new Uint8Array([0x49, 0x44, 0x33]), "audio.mp3");
assert.equal(oszBytes[0], 0x50); // 'P'
assert.equal(oszBytes[1], 0x4b); // 'K'

const shapes = buildPlayfieldShapes(resolvedEvents, 1000, 4.0, 9.2);
assert.ok(shapes.length > 5);

console.log(
  `PASS: 79 tags, BLAKE2b parity, stereo HPSS bit-exact parity, ${bpm.toFixed(1)} BPM, Blood WASM ${rating.stars.toFixed(2)}* (${Math.round(rating.pp)} pp), ${shapes.length} canvas shapes`,
);
