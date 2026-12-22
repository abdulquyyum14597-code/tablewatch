import { clock, type Video, type ZoneEvent } from "@/lib/api";

type Bar = { from: number; to: number; className: string; label: string };

function bars(e: ZoneEvent, kind: string, duration: number): Bar[] {
  if (e.t !== undefined) {
    const label = e.type === "entry" ? "came in" : "went out";
    const className = e.type === "entry" ? "bg-bottle" : "bg-tile ring-2 ring-inset ring-bottle";
    return [{ from: e.t, to: e.t + duration * 0.008, className, label: `${label} at ${clock(e.t)}` }];
  }
  const [start, end] = [e.start ?? 0, e.end ?? 0];
  if (kind === "counter") {
    return [{ from: start, to: end, className: "bg-served/60", label: `#${e.person} at the counter from ${clock(start)}` }];
  }
  const served = e.served_at ?? end;
  const wait = { from: start, to: served, className: "bg-ticket", label: `waiting from ${clock(start)}` };
  const after = { from: served, to: end, className: "bg-served", label: `staff came at ${clock(served)}` };
  return [wait, after].filter((b) => b.to > b.from);
}

const KEYS = [
  ["table", "bg-ticket", "Guests, no staff visit yet"],
  ["table", "bg-served", "After staff came"],
  ["counter", "bg-served/60", "Someone at the counter"],
  ["door", "bg-bottle", "Came in"],
  ["door", "ring-2 ring-inset ring-bottle", "Went out"],
];

/** One row for each area, lined up with the video. Yellow is waiting. */
export function Timeline({ video, time, onSeek }: { video: Video; time: number; onSeek: (t: number) => void }) {
  const zones = video.zones ?? [];
  if (!zones.length) return null;
  const pct = (t: number) => `${(Math.min(t, video.duration) / video.duration) * 100}%`;
  return (
    <section aria-label="Timeline" className="mt-4">
      {!video.staff_ids?.length && (
        <p className="mb-2 text-sm text-alarm">No staff are marked, so staff are counted as guests and waiting times are not reliable.</p>
      )}
      <div className="grid grid-cols-[6.5rem_1fr] gap-x-3 gap-y-1.5 sm:grid-cols-[9rem_1fr]">
        {zones.map((z) => (
          <div key={z.name} className="contents">
            <span className="truncate text-sm leading-7 font-bold">{z.name}</span>
            <div className="relative h-7 overflow-hidden rounded-sm bg-line/50">
              {(z.events ?? []).flatMap((e, i) =>
                bars(e, z.kind, video.duration).map((b, j) => (
                  <button
                    key={`${i}-${j}`}
                    title={b.label}
                    aria-label={`${z.name}: ${b.label}. Go there.`}
                    onClick={() => onSeek(b.from)}
                    className={`absolute inset-y-0 min-w-1.5 ${b.className} hover:brightness-90`}
                    style={{ left: pct(b.from), width: `${((b.to - b.from) / video.duration) * 100}%` }}
                  />
                )),
              )}
              <span className="pointer-events-none absolute inset-y-0 w-0.5 bg-ink" style={{ left: pct(time) }} />
            </div>
          </div>
        ))}
      </div>
      <p className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-sm text-quiet">
        {KEYS.filter(([kind]) => zones.some((z) => z.kind === kind)).map(([, look, text]) => (
          <span key={text}>
            <i className={`mr-1.5 inline-block size-3 ${look}`} />
            {text}
          </span>
        ))}
      </p>
    </section>
  );
}
