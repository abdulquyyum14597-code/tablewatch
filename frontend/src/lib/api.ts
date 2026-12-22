export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Point = [number, number];
export type Kind = "table" | "counter" | "door";
export type ZoneEvent = {
  start?: number;
  end?: number;
  served_at?: number | null;
  wait_s?: number | null;
  type?: "entry" | "exit";
  t?: number;
  person?: number;
};
export type Zone = { name: string; kind: Kind; poly: Point[]; events?: ZoneEvent[] };
/** Corrections by the user. They win over the clothing match. */
export type Roles = Record<number, "staff" | "customer">;

export type Video = {
  id: string;
  name: string;
  status: "queued" | "working" | "ready" | "failed";
  progress?: number;
  duration: number;
  width: number;
  height: number;
  sample: boolean;
  credit?: string;
  error?: string;
  zones?: Zone[];
  staff?: number[];
  roles?: Roles;
  staff_ids?: number[];
  suggestions?: string[];
};
export type ProofBox = { id: number | null; label: string; box: [number, number, number, number] };
export type Proof = { t: number; clock: string; boxes: ProofBox[] };
export type Answer = {
  answer: string;
  ai_judgement?: boolean;
  proof?: Proof | null;
  steps?: { tool: string; args: string; result: Record<string, unknown> }[];
};
export type Boxes = Record<string, [number, number, number, number, number][]>;

export async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API}/api${path}`, init);
  } catch {
    throw new Error("The server did not answer. It may be waking up. Try again in 20 seconds.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "That did not work. Check what you entered.");
  }
  return data as T;
}

export const send = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const clock = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
