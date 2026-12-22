"use client";

import { useEffect, useMemo, useRef, type RefObject } from "react";
import { API, type Boxes, type Point, type Proof, type Roles, type Video, type Zone } from "@/lib/api";

const rect = (z: Zone) => {
  const xs = z.poly.map((p) => p[0]);
  const ys = z.poly.map((p) => p[1]);
  return { x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) };
};
const toPoly = (x1: number, y1: number, x2: number, y2: number): Point[] => [
  [x1, y1],
  [x2, y1],
  [x2, y2],
  [x1, y2],
];
const clamp = (v: number, a: number, b: number) => Math.min(Math.max(v, a), b);

type Props = {
  video: Video;
  boxes: Boxes;
  proof: Proof | null;
  time: number;
  player: RefObject<HTMLVideoElement | null>;
  onTime: (t: number) => void;
  onPlay: () => void;
  editing: "areas" | "staff" | null;
  zones: Zone[];
  selected: number;
  onZones: (z: Zone[]) => void;
  staff: number[];
  roles: Roles;
  onRole: (id: number, isStaff: boolean) => void;
};

/** The video with outlines on top. In setup it also moves areas and marks staff. */
export function Player(p: Props) {
  const stage = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; from: ReturnType<typeof rect>; resize: boolean } | null>(null);
  const times = useMemo(() => Object.keys(p.boxes).sort((a, b) => +a - +b), [p.boxes]);
  const { player, onTime } = p;

  useEffect(() => {
    let id = 0;
    const tick = () => {
      if (player.current) onTime(player.current.currentTime);
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [player, onTime]);

  const near = times.reduce((best, k) => (Math.abs(+k - p.time) < Math.abs(+best - p.time) ? k : best), times[0]);
  const people = near !== undefined && Math.abs(+near - p.time) < 0.5 ? p.boxes[near] : [];
  const staffNow = new Set([...(p.video.staff_ids ?? []), ...p.staff].filter((id) => p.roles[id] !== "customer"));
  const shown = p.proof
    ? p.proof.boxes.map((b) => ({ id: b.id, label: b.label, xy: b.box }))
    : people.map(([id, ...xy]) => ({ id: id as number | null, label: `#${id}`, xy: xy as number[] }));

  const change = (i: number, x1: number, y1: number, x2: number, y2: number) =>
    p.onZones(p.zones.map((z, k) => (k === i ? { ...z, poly: toPoly(x1, y1, x2, y2) } : z)));

  const moveBy = (i: number, dx: number, dy: number, resize: boolean, r = rect(p.zones[i])) => {
    if (resize) return change(i, r.x1, r.y1, clamp(r.x2 + dx, r.x1 + 0.04, 1), clamp(r.y2 + dy, r.y1 + 0.04, 1));
    const x = clamp(r.x1 + dx, 0, 1 - (r.x2 - r.x1));
    const y = clamp(r.y1 + dy, 0, 1 - (r.y2 - r.y1));
    change(i, x, y, x + r.x2 - r.x1, y + r.y2 - r.y1);
  };

  return (
    <div
      ref={stage}
      className="stage relative overflow-hidden rounded-lg bg-ink"
      style={{ aspectRatio: `${p.video.width} / ${p.video.height}` }}
      onPointerMove={(e) => {
        const box = stage.current?.getBoundingClientRect();
        if (!drag.current || !box) return;
        const d = drag.current;
        moveBy(p.selected, (e.clientX - d.x) / box.width, (e.clientY - d.y) / box.height, d.resize, d.from);
      }}
      onPointerUp={() => (drag.current = null)}
      onPointerCancel={() => (drag.current = null)}
    >
      <video
        ref={player}
        src={`${API}/api/videos/${p.video.id}/file`}
        controls={!p.editing}
        muted
        playsInline
        preload="auto"
        onPlay={p.onPlay}
        onSeeked={(e) => p.proof && Math.abs(e.currentTarget.currentTime - p.proof.t) > 0.5 && p.onPlay()}
        className="absolute inset-0 size-full"
        aria-label={`Video: ${p.video.name}`}
      />
      <div className="pointer-events-none absolute inset-0">
        {p.zones.map((z, i) => {
          const r = rect(z);
          const edit = p.editing === "areas";
          return (
            <div key={i}>
              <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="absolute inset-0 size-full" aria-hidden>
                <polygon
                  points={z.poly.map((q) => q.join(",")).join(" ")}
                  fill={edit && i === p.selected ? "rgb(255 255 255 / .28)" : "rgb(255 255 255 / .08)"}
                  stroke="white"
                  strokeWidth={edit && i === p.selected ? 3 : 1.5}
                  strokeDasharray="6 5"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
              <span
                className={`absolute bg-white/90 px-1.5 text-xs font-bold text-ink ${edit ? "" : "max-sm:hidden"}`}
                style={{ left: `${r.x1 * 100}%`, top: `${r.y1 * 100}%` }}
              >
                {z.name}
              </span>
              {edit && i === p.selected && (
                <div
                  role="button"
                  tabIndex={0}
                  aria-label={`${z.name}. Arrow keys move it. Shift and arrow keys change its size.`}
                  className="pointer-events-auto absolute cursor-move touch-none"
                  style={{
                    left: `${r.x1 * 100}%`,
                    top: `${r.y1 * 100}%`,
                    width: `${(r.x2 - r.x1) * 100}%`,
                    height: `${(r.y2 - r.y1) * 100}%`,
                  }}
                  onPointerDown={(e) => {
                    const resize = (e.target as HTMLElement).dataset.corner === "1";
                    e.currentTarget.setPointerCapture(e.pointerId); // keeps the drag when the pointer leaves the video
                    drag.current = { x: e.clientX, y: e.clientY, from: r, resize };
                  }}
                  onKeyDown={(e) => {
                    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
                    if (!step) return;
                    e.preventDefault();
                    moveBy(i, step[0] * 0.02, step[1] * 0.02, e.shiftKey);
                  }}
                >
                  <span data-corner="1" className="absolute -right-1 -bottom-1 size-6 cursor-nwse-resize rounded-sm bg-white" />
                </div>
              )}
            </div>
          );
        })}
        {p.editing !== "areas" &&
          shown.map((b, i) => {
            const isStaff = b.id !== null && staffNow.has(b.id);
            const strong = p.proof || p.editing === "staff";
            const style = {
              left: `${b.xy[0] * 100}%`,
              top: `${b.xy[1] * 100}%`,
              width: `${(b.xy[2] - b.xy[0]) * 100}%`,
              height: `${(b.xy[3] - b.xy[1]) * 100}%`,
            };
            const look = `absolute border-white ${strong ? "border-[3px]" : "border"} ${isStaff ? "border-served!" : ""}`;
            const tag = (
              <span className={`absolute top-0 left-0 px-1 text-xs font-bold ${isStaff ? "bg-bottle text-white" : "bg-white text-ink"}`}>
                {isStaff ? `Staff ${b.label}` : b.label}
              </span>
            );
            if (p.editing !== "staff" || b.id === null) {
              return (
                <div key={i} className={look} style={style}>
                  {(strong || isStaff) && tag}
                </div>
              );
            }
            const id = b.id;
            return (
              <button
                key={i}
                aria-pressed={isStaff}
                aria-label={`Person ${id} is staff`}
                onClick={() => p.onRole(id, !isStaff)}
                className={`${look} pointer-events-auto hover:bg-white/20`}
                style={style}
              >
                {tag}
              </button>
            );
          })}
      </div>
    </div>
  );
}
