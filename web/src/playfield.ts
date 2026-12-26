/** Pure osu!standard playfield renderer producing `effect/ui/html` Canvas shapes. */

import { Canvas } from "effect/ui/html";
import { OBJ_SLIDER, OBJ_SPINNER, PLAYFIELD_H, PLAYFIELD_W, type GeneratedEvent } from "./engine/schema.ts";

export const SCENE_W = 600;
export const SCENE_H = 450;
const PAD_X = (SCENE_W - PLAYFIELD_W) * 0.5; // 44
const PAD_Y = (SCENE_H - PLAYFIELD_H) * 0.5; // 33

const COMBO_COLORS = [
  "#ff66aa", // osu! pink
  "#38bdf8", // sky cyan
  "#a78bfa", // violet
  "#34d399", // emerald
  "#fbbf24", // amber
] as const;

export function arToPreemptMs(ar: number): number {
  if (ar < 5) return 1200 + (600 * (5 - ar)) / 5;
  if (ar > 5) return 1200 - (750 * (ar - 5)) / 5;
  return 1200;
}

export function arToFadeInMs(ar: number): number {
  if (ar < 5) return 800 + (400 * (5 - ar)) / 5;
  if (ar > 5) return 800 - (500 * (ar - 5)) / 5;
  return 800;
}

export function csToRadiusPx(cs: number): number {
  return 54.4 - 4.48 * cs;
}

function evalSliderPoint(ev: GeneratedEvent, progress: number): [number, number] {
  const t = Math.max(0, Math.min(1, progress));
  const anchors = ev.anchors;
  if (!anchors || anchors.length < 2) {
    return [ev.x, ev.y];
  }
  if (ev.curveType === "L" || anchors.length === 2) {
    const [x0, y0] = anchors[0];
    const [x1, y1] = anchors[anchors.length - 1];
    return [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t];
  }
  // De Casteljau cubic/general Bezier evaluation
  let pts: [number, number][] = anchors.map(([x, y]) => [x, y]);
  while (pts.length > 1) {
    const next: [number, number][] = [];
    for (let i = 0; i < pts.length - 1; i++) {
      next.push([
        pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t,
        pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t,
      ]);
    }
    pts = next;
  }
  return pts[0];
}

function sampleSliderPolyline(ev: GeneratedEvent, steps = 20): [number, number][] {
  const anchors = ev.anchors;
  if (!anchors || anchors.length < 2) return [[ev.x, ev.y]];
  if (ev.curveType === "L" || anchors.length === 2) {
    return [
      [anchors[0][0], anchors[0][1]],
      [anchors[anchors.length - 1][0], anchors[anchors.length - 1][1]],
    ];
  }
  const out: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    out.push(evalSliderPoint(ev, i / steps));
  }
  return out;
}

function sliderPathCommands(pts: readonly [number, number][]): Canvas.PathCommand[] {
  if (pts.length === 0) return [];
  const cmds: Canvas.PathCommand[] = [
    Canvas.PathCommand.MoveTo({ x: PAD_X + pts[0][0], y: PAD_Y + pts[0][1] }),
  ];
  for (let i = 1; i < pts.length; i++) {
    cmds.push(Canvas.PathCommand.LineTo({ x: PAD_X + pts[i][0], y: PAD_Y + pts[i][1] }));
  }
  return cmds;
}

/** Build the ordered `Canvas.Shape[]` scene for the playfield at `timeMs`. */
export function buildPlayfieldShapes(
  events: readonly GeneratedEvent[],
  timeMs: number,
  circleSize: number,
  approachRate: number,
): Canvas.Shape[] {
  const shapes: Canvas.Shape[] = [
    // Backdrop
    Canvas.Rect({
      x: 0,
      y: 0,
      width: SCENE_W,
      height: SCENE_H,
      fill: "#0b0d14",
    }),
    // Playfield bounds (512x384)
    Canvas.Rect({
      x: PAD_X,
      y: PAD_Y,
      width: PLAYFIELD_W,
      height: PLAYFIELD_H,
      fill: "#111521",
      stroke: "rgba(255, 255, 255, 0.14)",
      lineWidth: 1.5,
    }),
  ];

  // Subtle center crosshair
  shapes.push(
    Canvas.Path({
      commands: [
        Canvas.PathCommand.MoveTo({ x: PAD_X + PLAYFIELD_W * 0.5, y: PAD_Y }),
        Canvas.PathCommand.LineTo({ x: PAD_X + PLAYFIELD_W * 0.5, y: PAD_Y + PLAYFIELD_H }),
        Canvas.PathCommand.MoveTo({ x: PAD_X, y: PAD_Y + PLAYFIELD_H * 0.5 }),
        Canvas.PathCommand.LineTo({ x: PAD_X + PLAYFIELD_W, y: PAD_Y + PLAYFIELD_H * 0.5 }),
      ],
      stroke: "rgba(255, 255, 255, 0.04)",
      lineWidth: 1,
    }),
  );

  if (events.length === 0) {
    shapes.push(
      Canvas.Text({
        x: SCENE_W * 0.5,
        y: SCENE_H * 0.5,
        content: "Generate a beatmap to preview the playfield",
        font: "500 14px system-ui, sans-serif",
        fill: "rgba(255, 255, 255, 0.35)",
        align: "center",
        baseline: "middle",
      }),
    );
    return shapes;
  }

  const preempt = arToPreemptMs(approachRate);
  const fadeIn = arToFadeInMs(approachRate);
  const fadeOut = 210;
  const r = csToRadiusPx(circleSize);

  // Compute combo index & color for visible window
  let comboColorIdx = 0;
  let comboNumber = 0;
  const visible: {
    readonly ev: GeneratedEvent;
    readonly color: string;
    readonly comboNum: number;
  }[] = [];

  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    if (ev.newCombo || i === 0) {
      if (i > 0) comboColorIdx = (comboColorIdx + 1) % COMBO_COLORS.length;
      comboNumber = 1;
    } else {
      comboNumber += 1;
    }

    const appearAt = ev.timeMs - preempt;
    const vanishAt = ev.endTimeMs + fadeOut;
    if (timeMs >= appearAt && timeMs <= vanishAt) {
      visible.push({ ev, color: COMBO_COLORS[comboColorIdx], comboNum: comboNumber });
    }
    if (appearAt > timeMs + 50) break;
  }

  // Draw follow points between consecutive visible objects
  for (let i = 1; i < visible.length; i++) {
    const prev = visible[i - 1].ev;
    const curr = visible[i].ev;
    if (curr.newCombo || prev.objType === OBJ_SPINNER || curr.objType === OBJ_SPINNER) continue;
    const [px, py] =
      prev.objType === OBJ_SLIDER && prev.anchors && prev.anchors.length >= 2
        ? (prev.repeats ?? 1) % 2 === 1
          ? prev.anchors[prev.anchors.length - 1]
          : prev.anchors[0]
        : [prev.x, prev.y];
    const opacity = Math.max(0, Math.min(0.45, (timeMs - (curr.timeMs - preempt)) / Math.max(1, fadeIn)));
    shapes.push(
      Canvas.Group({
        opacity,
        shapes: [
          Canvas.Path({
            commands: [
              Canvas.PathCommand.MoveTo({ x: PAD_X + px, y: PAD_Y + py }),
              Canvas.PathCommand.LineTo({ x: PAD_X + curr.x, y: PAD_Y + curr.y }),
            ],
            stroke: "rgba(255, 255, 255, 0.35)",
            lineWidth: 2,
            lineCap: "round",
          }),
        ],
      }),
    );
  }

  // Draw objects back-to-front (latest object behind earliest object)
  for (let i = visible.length - 1; i >= 0; i--) {
    const { ev, color, comboNum } = visible[i];
    const dtStart = ev.timeMs - timeMs;
    const dtEnd = timeMs - ev.endTimeMs;

    let alpha = 1.0;
    if (dtStart > preempt - fadeIn) {
      alpha = Math.max(0, Math.min(1, (preempt - dtStart) / Math.max(1, fadeIn)));
    } else if (dtEnd > 0) {
      alpha = Math.max(0, 1 - dtEnd / fadeOut);
    }
    if (alpha <= 0.01) continue;

    const itemShapes: Canvas.Shape[] = [];

    if (ev.objType === OBJ_SPINNER) {
      const dur = Math.max(1, ev.endTimeMs - ev.timeMs);
      const frac = Math.max(0, Math.min(1, (timeMs - ev.timeMs) / dur));
      const spinR = Math.max(16, 150 * (1 - 0.72 * frac));
      itemShapes.push(
        Canvas.Circle({
          x: PAD_X + 256,
          y: PAD_Y + 192,
          radius: spinR,
          fill: "rgba(56, 189, 248, 0.14)",
          stroke: "#38bdf8",
          lineWidth: 3,
        }),
        Canvas.Circle({
          x: PAD_X + 256,
          y: PAD_Y + 192,
          radius: 10,
          fill: "#ffffff",
        }),
      );
    } else if (ev.objType === OBJ_SLIDER) {
      const poly = sampleSliderPolyline(ev, 24);
      const cmds = sliderPathCommands(poly);
      if (cmds.length >= 2) {
        // Outer white border
        itemShapes.push(
          Canvas.Path({
            commands: cmds,
            stroke: "rgba(255, 255, 255, 0.85)",
            lineWidth: r * 2,
            lineCap: "round",
            lineJoin: "round",
          }),
          // Inner tinted body
          Canvas.Path({
            commands: cmds,
            stroke: "rgba(18, 22, 34, 0.88)",
            lineWidth: Math.max(4, r * 2 - 7),
            lineCap: "round",
            lineJoin: "round",
          }),
          // Subtle color core highlight
          Canvas.Path({
            commands: cmds,
            stroke: color,
            lineWidth: Math.max(2, r * 0.45),
            lineCap: "round",
            lineJoin: "round",
          }),
        );
      }

      // Repeat badge on tail if repeats > 1
      const repeats = ev.repeats ?? 1;
      if (repeats > 1 && poly.length >= 2) {
        const tail = poly[poly.length - 1];
        itemShapes.push(
          Canvas.Circle({
            x: PAD_X + tail[0],
            y: PAD_Y + tail[1],
            radius: r * 0.45,
            fill: "rgba(255, 255, 255, 0.9)",
          }),
          Canvas.Text({
            x: PAD_X + tail[0],
            y: PAD_Y + tail[1],
            content: `${repeats}x`,
            font: `700 ${Math.max(10, Math.round(r * 0.42))}px system-ui, sans-serif`,
            fill: "#0b0d14",
            align: "center",
            baseline: "middle",
          }),
        );
      }

      // Slider head (fades slightly once active)
      if (timeMs <= ev.timeMs + 60) {
        itemShapes.push(
          Canvas.Circle({
            x: PAD_X + ev.x,
            y: PAD_Y + ev.y,
            radius: r,
            fill: color,
            stroke: "#ffffff",
            lineWidth: 3.5,
          }),
          Canvas.Text({
            x: PAD_X + ev.x,
            y: PAD_Y + ev.y + 1,
            content: String(comboNum),
            font: `700 ${Math.max(12, Math.round(r * 0.72))}px system-ui, sans-serif`,
            fill: "#ffffff",
            align: "center",
            baseline: "middle",
          }),
        );
      }

      // Animated slider ball while active
      if (timeMs >= ev.timeMs && timeMs <= ev.endTimeMs) {
        const spanDur = Math.max(1, (ev.endTimeMs - ev.timeMs) / Math.max(1, repeats));
        const rawSpan = (timeMs - ev.timeMs) / spanDur;
        const spanIdx = Math.floor(rawSpan);
        const frac = rawSpan - spanIdx;
        const prog = spanIdx % 2 === 1 ? 1 - frac : frac;
        const [bx, by] = evalSliderPoint(ev, prog);
        itemShapes.push(
          Canvas.Circle({
            x: PAD_X + bx,
            y: PAD_Y + by,
            radius: r * 1.35,
            stroke: "rgba(255, 255, 255, 0.55)",
            lineWidth: 2,
          }),
          Canvas.Circle({
            x: PAD_X + bx,
            y: PAD_Y + by,
            radius: r * 0.78,
            fill: "#ffffff",
            stroke: color,
            lineWidth: 3,
          }),
        );
      }
    } else {
      // Hit circle
      const hitExpand = dtEnd > 0 ? 1 + 0.25 * (dtEnd / fadeOut) : 1;
      itemShapes.push(
        Canvas.Circle({
          x: PAD_X + ev.x,
          y: PAD_Y + ev.y,
          radius: r * hitExpand,
          fill: color,
          stroke: "#ffffff",
          lineWidth: 3.5,
        }),
        Canvas.Text({
          x: PAD_X + ev.x,
          y: PAD_Y + ev.y + 1,
          content: String(comboNum),
          font: `700 ${Math.max(12, Math.round(r * 0.72))}px system-ui, sans-serif`,
          fill: "#ffffff",
          align: "center",
          baseline: "middle",
        }),
      );
    }

    // Approach circle before hit time
    if (ev.objType !== OBJ_SPINNER && dtStart > 0 && dtStart <= preempt) {
      const ratio = dtStart / preempt;
      const appR = r * (1 + 2.4 * ratio);
      itemShapes.push(
        Canvas.Circle({
          x: PAD_X + ev.x,
          y: PAD_Y + ev.y,
          radius: appR,
          stroke: color,
          lineWidth: 2.5,
        }),
      );
    }

    shapes.push(Canvas.Group({ opacity: alpha, shapes: itemShapes }));
  }

  return shapes;
}
