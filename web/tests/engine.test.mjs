/** Node unit & parity tests for Mappu's unified Blood WASM core + browser engine. */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  computeStereoHpssSpec,
  detectAudioRedlines,
  sampleSpec3TapFloat,
} from "../src/engine/audioSpec.ts";
import { createMappuCoreFromBytes } from "../src/engine/mappuCore.ts";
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
const wasmPath = path.resolve(__dirname, "../public/mappu_core.wasm");

const core = await createMappuCoreFromBytes(fs.readFileSync(wasmPath));

// 1. Canonical tag count & BLAKE2b mapper ID parity with Python `mappu.placement.styles`
assert.equal(STD_TAG_NAMES.length, 79);
assert.equal(hashMapperId(""), 0);
assert.equal(hashMapperId("0"), 0);
assert.equal(hashMapperId("2"), 151);
assert.equal(hashMapperId("123456"), 768);
assert.equal(hashMapperId("4504101"), 1896);
assert.equal(hashMapperId("9999999"), 3801);
assert.equal(encodeTagNames(["style/clean", "streams/flow aim"]).reduce((a, b) => a + b, 0), 2);

// 2. Unified Blood WASM physics, cursor state, slider curve & cursor advance
const cs = core.encodeCursorState(120, 240, 0.5, 2, true, 85);
assert.equal(cs.length, 46);
assert.ok(cs.every(Number.isFinite));

const { validDist, validPair } = core.validPolarMasks(30, 30, 0.0, 90.0, false, 24.0, true);
assert.equal(validDist.length, 96);
assert.equal(validPair.length, 96 * 72);
assert.equal(validDist[0], 1);
assert.equal(validPair[40 * 72 + 0], 0); // acute 180 deg fast snap blocked

const exitMask = core.validSliderExitMask(20, 20, 0.0, 120.0, 12.0);
assert.equal(exitMask.length, 72);
assert.ok(exitMask.some((v) => v === 1));

const uVec = core.decodeSliderCurve(0.0, 36, 24, 10, 16, 10, 16);
assert.ok(Math.abs(uVec[2][0] - 1.0) < 1e-6);
const [nex, ney] = core.advanceSliderCursor(100, 100, uVec, 120, 1, 0.0);
assert.ok(Math.abs(nex - 220) < 1e-6 && Math.abs(ney - 100) < 1e-6);
const curve = core.reconstructSliderCurve(100, 100, uVec, 120);
assert.equal(curve.curveType, "L");
assert.deepEqual(curve.anchors, [[220, 100]]);

// 3. Stereo HPSS spectrogram bit-exact parity with PyTorch `compute_stereo_hpss_spec`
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

// 4. Stage-0 BPM detection + beat grid + 3-tap sampling
const redlines = detectAudioRedlines(left, right, sr, { meter: 4 });
const bpm = 60000 / redlines[0][1];
assert.ok(Math.abs(bpm - 140) < 0.25, `expected ~140 BPM, got ${bpm}`);
const grid = buildBeatGridFromRedlines(redlines, redlines[0][0], 3900);
const sampled = sampleSpec3TapFloat(specInt8, nFrames, 4000, grid.slotTimeMs);
assert.ok(sampled.every(Number.isFinite));

assert.equal(
  buildGlobalCond({
    targetSr: 5.5,
    circleSize: 4.0,
    approachRate: 9.2,
    overallDifficulty: 8.5,
    sliderMultiplier: 1.75,
    year: 2024,
  }).length,
  9,
);

// 5. Multi-redline SV reset + unified Blood WASM candidate scoring + .osz + Canvas shapes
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
const { osuText, resolvedEvents } = decodeToOsu(core, grid.slotTimeMs, multiRedlines, events, {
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
assert.equal(resolvedEvents.length, 32);

const scored = core.scoreCandidate(osuText, 5.5, 4.0, true);
assert.ok(scored.rating.stars > 1.0 && Number.isFinite(scored.rating.pp));
assert.ok(scored.consecOverlap >= 0 && scored.consecOverlap <= 1);
assert.ok(scored.score >= Math.abs(scored.rating.stars - 5.5) - 1e-9);

const oszBytes = buildOszBytes(osuText, "test.osu", new Uint8Array([0x49, 0x44, 0x33]), "audio.mp3");
assert.equal(oszBytes[0], 0x50);
assert.equal(oszBytes[1], 0x4b);

const shapes = buildPlayfieldShapes(resolvedEvents, 1000, 4.0, 9.2);
assert.ok(shapes.length > 5);

console.log(
  `PASS: unified Blood WASM core (7/7 exports), 79 tags, BLAKE2b + stereo HPSS parity, ${bpm.toFixed(1)} BPM, scored ${scored.rating.stars.toFixed(2)}* (${Math.round(scored.rating.pp)} pp, loss=${scored.score.toFixed(3)}), ${shapes.length} canvas shapes`,
);
