"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Chat } from "@/components/Chat";
import { Player } from "@/components/Player";
import { Timeline } from "@/components/Timeline";
import { call, send, type Boxes, type Kind, type Proof, type Roles, type Video, type Zone } from "@/lib/api";

const KINDS: { kind: Kind; name: string }[] = [
  { kind: "table", name: "Table" },
  { kind: "counter", name: "Counter" },
  { kind: "door", name: "Door" },
];
const quiet = "rounded-md bg-tile px-3 py-2 text-sm font-bold hover:bg-line disabled:opacity-50";

export function App() {
  const [samples, setSamples] = useState<Video[]>([]);
  const [video, setVideo] = useState<Video | null>(null);
  const [boxes, setBoxes] = useState<Boxes>({});
  const [proof, setProof] = useState<Proof | null>(null);
  const [time, setTime] = useState(0);
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const [editing, setEditing] = useState<"areas" | "staff" | null>(null);
  const [zones, setZones] = useState<Zone[]>([]);
  const [selected, setSelected] = useState(0);
  const [staff, setStaff] = useState<number[]>([]);
  const [roles, setRoles] = useState<Roles>({});
  const player = useRef<HTMLVideoElement>(null);

  const latest = useRef("");

  const open = useCallback(async (id: string) => {
    latest.current = id;
    try {
      const v = await call<Video>(`/videos/${id}`);
      const b = v.status === "ready" ? await call<Boxes>(`/videos/${id}/boxes`) : {};
      if (latest.current !== id) return true; // another video was opened meanwhile
      setBoxes(b);
      setVideo(v);
      setZones(v.zones ?? []);
      setStaff(v.staff ?? []);
      setRoles(v.roles ?? {});
      setProof(null);
      setEditing(null);
      setError("");
      window.history.replaceState(null, "", `?v=${id}`);
      return true;
    } catch (e) {
      if (latest.current === id) setError((e as Error).message);
      return false;
    }
  }, []);

  useEffect(() => {
    const wanted = new URLSearchParams(window.location.search).get("v");
    call<Video[]>("/videos")
      .then(async (list) => {
        setSamples(list);
        if (wanted && (await open(wanted))) return;
        if (list[0]) {
          await open(list[0].id);
          if (wanted) setError("That video was not found. Uploads are deleted after 24 hours. Here is a sample.");
        } else setError("There are no sample videos yet. Upload one to start.");
      })
      .catch((e: Error) => setError(e.message));
  }, [open]);

  const waiting = video?.status === "queued" || video?.status === "working";
  useEffect(() => {
    if (!waiting || !video) return;
    const id = setInterval(() => latest.current === video.id && open(video.id), 3000);
    return () => clearInterval(id);
  }, [waiting, video, open]);

  const seek = useCallback((t: number) => {
    if (!player.current) return;
    player.current.pause();
    player.current.currentTime = t;
  }, []);
  const showProof = useCallback(
    (p: Proof) => {
      seek(p.t);
      setProof(p);
      const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      player.current?.scrollIntoView({ block: "nearest", behavior: calm ? "auto" : "smooth" });
    },
    [seek],
  );
  const clearProof = useCallback(() => setProof(null), []);

  const upload = async (file?: File) => {
    if (!file) return;
    if (file.size > 50 * 1024 * 1024) return setError("The file is larger than 50 MB. Choose a shorter clip.");
    const body = new FormData();
    body.append("file", file);
    setSending(true);
    setError("");
    try {
      const v = await call<Video>("/videos", { method: "POST", body });
      setSamples((list) => [...list, v]); // so the visitor can come back to it
      await open(v.id);
    } catch (e) {
      setError((e as Error).message);
    }
    setSending(false);
  };

  const add = (kind: Kind, name: string) => {
    let n = 1;
    while (zones.some((z) => z.name === `${name} ${n}`)) n++;
    const poly: Zone["poly"] = [
      [0.35, 0.45],
      [0.65, 0.45],
      [0.65, 0.85],
      [0.35, 0.85],
    ];
    setSelected(zones.length);
    setZones([...zones, { name: `${name} ${n}`, kind, poly }]);
  };

  const setRole = (id: number, isStaff: boolean) => {
    const others = Object.fromEntries(Object.entries(roles).filter(([k]) => +k !== id));
    setRoles(isStaff ? others : { ...others, [id]: "customer" });
    setStaff(isStaff ? [...staff, id] : staff.filter((s) => s !== id));
  };

  const save = async () => {
    if (!video) return;
    try {
      const body = { zones: zones.map(({ name, kind, poly }, i) => ({ name: name.trim() || `Area ${i + 1}`, kind, poly })), staff, roles };
      const v = await call<Video>(`/videos/${video.id}/setup`, send("PUT", body));
      setVideo(v);
      setZones(v.zones ?? []);
      setEditing(null);
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div className="mx-auto max-w-[96rem] px-4 pb-10 sm:px-6">
      <header className="flex flex-wrap items-center gap-x-6 gap-y-3 py-4">
        <h1 className="font-display text-2xl font-extrabold tracking-tight">TableWatch</h1>
        <label className="flex min-w-0 items-center gap-2 text-sm">
          <span className="text-quiet">Video</span>
          <select
            className="min-w-0 rounded-md border border-quiet bg-tile px-2 py-2 font-bold"
            value={video?.id ?? ""}
            onChange={(e) => {
              if (!editing || window.confirm("Leave without saving your changes?")) open(e.target.value);
            }}
          >
            {video && !samples.some((s) => s.id === video.id) && <option value={video.id}>{video.name}</option>}
            {samples.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
        </label>
        <label className={`${quiet} cursor-pointer focus-within:outline-3 focus-within:outline-bottle sm:ml-auto`}>
          {sending ? "Uploading…" : "Upload your own clip"}
          <input
            type="file"
            accept="video/*"
            className="sr-only"
            disabled={sending}
            onChange={(e) => {
              upload(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
      </header>
      {error && (
        <p role="alert" className="mb-4 rounded-md bg-tile px-4 py-3 text-alarm">
          {error}
        </p>
      )}
      <main className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_25rem]">
        <div className="min-w-0">
          {!video && !error && <p className="py-24 text-center text-quiet">Loading the video…</p>}
          {waiting && (
            <div className="grid min-h-72 place-content-center rounded-lg bg-tile p-8 text-center" role="status">
              <p className="font-display text-2xl font-bold">
                {video?.progress ? `Finding people: ${Math.round(video.progress * 100)}%` : "Waiting to start"}
              </p>
              <p className="mt-2 text-quiet">A one-minute clip takes a few minutes. Keep this page open, or save its address.</p>
            </div>
          )}
          {video?.status === "failed" && <p className="rounded-lg bg-tile p-8 text-alarm">{video.error} Try a different clip.</p>}
          {video?.status === "ready" && (
            <>
              <Player
                key={video.id}
                {...{ video, boxes, proof, time, player, editing, zones, selected, staff, roles }}
                onTime={setTime}
                onPlay={clearProof}
                onZones={setZones}
                onRole={setRole}
              />
              {!editing && <Timeline video={video} time={time} onSeek={(t) => (setProof(null), seek(t))} />}
              {!video.sample && (
                <div className="mt-4 rounded-lg bg-tile p-4">
                  {!editing && (
                    <div className="flex flex-wrap items-center gap-3">
                      <p className="mr-auto">
                        {!zones.length ? "Mark your tables and staff to measure waiting times." : staff.length ? "Areas and staff are set." : "Areas are set. Mark your staff too, to measure waiting times."}
                      </p>
                      <button className={`${quiet} bg-enamel`} onClick={() => (seek(time), setProof(null), setEditing("areas"))}>
                        Mark areas
                      </button>
                      <button className={`${quiet} bg-enamel`} onClick={() => (seek(time), setProof(null), setEditing("staff"))}>
                        Mark staff
                      </button>
                    </div>
                  )}
                  {editing === "areas" && (
                    <div className="space-y-3">
                      <p>Add an area, then drag it over the floor or seats where people stand or sit. The app looks at the bottom of each person, near their feet, so covering their heads is not enough. Drag its corner to resize it. For a door, cover the doorway down to the doorstep, but not the floor in front of it. Table stays under 8 seconds are ignored.</p>
                      <div className="flex flex-wrap gap-2">
                        {KINDS.map((k) => (
                          <button key={k.kind} disabled={zones.length >= 20} className={`${quiet} bg-enamel`} onClick={() => add(k.kind, k.name)}>
                            Add {k.name.toLowerCase()}
                          </button>
                        ))}
                      </div>
                      {zones.length >= 20 && <p className="text-sm text-quiet">20 areas is the most for one video.</p>}
                      {zones.map((z, i) => (
                        <div key={i} className="flex gap-2">
                          <input
                            aria-label={`Name of area ${i + 1}`}
                            value={z.name}
                            maxLength={40}
                            onFocus={() => setSelected(i)}
                            onChange={(e) => setZones(zones.map((q, k) => (k === i ? { ...q, name: e.target.value } : q)))}
                            className={`min-w-0 flex-1 rounded-md border px-3 py-1.5 ${i === selected ? "border-bottle ring-1 ring-bottle" : "border-line"}`}
                          />
                          <button
                            className={`${quiet} bg-enamel`}
                            aria-label={`Remove ${z.name}`}
                            onClick={() => (setZones(zones.filter((_, k) => k !== i)), setSelected(0))}
                          >
                            Remove
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                  {editing === "staff" && (
                    <div className="space-y-3">
                      <p>Click one to three staff members in the picture. After you save, others in similar clothes are marked too. If that marks a customer, click them again to correct it.</p>
                      <label className="flex items-center gap-3 text-sm">
                        Moment
                        <input
                          type="range"
                          min={0}
                          max={video.duration}
                          step={0.2}
                          value={time}
                          onChange={(e) => seek(+e.target.value)}
                          className="flex-1 accent-bottle"
                        />
                      </label>
                    </div>
                  )}
                  {editing && (
                    <div className="mt-4 flex gap-2">
                      <button className="rounded-md bg-bottle px-4 py-2 font-bold text-white hover:bg-ink" onClick={save}>
                        Save
                      </button>
                      <button
                        className={`${quiet} bg-enamel`}
                        onClick={() => (setZones(video.zones ?? []), setStaff(video.staff ?? []), setRoles(video.roles ?? {}), setEditing(null))}
                      >
                        Cancel
                      </button>
                    </div>
                  )}
                </div>
              )}
              <p className="mt-4 text-sm text-quiet">
                {video.credit ? `Video: ${video.credit}. ` : "This upload is deleted after 24 hours. "}
                No face recognition. Faces are blurred before a close-up goes to the AI.
              </p>
            </>
          )}
        </div>
        {video?.status === "ready" && <Chat key={video.id} video={video} onProof={showProof} />}
      </main>
    </div>
  );
}
