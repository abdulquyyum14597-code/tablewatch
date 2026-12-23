"use client";

import { useEffect, useRef, useState } from "react";
import { call, send, type Answer, type Proof, type Video } from "@/lib/api";

type Turn = { question: string; answer?: Answer; error?: string };

const DEFAULTS = ["How many people are there at the busiest moment?", "How many cups can you see?", "Who has the longest hair?"];
const DID: Record<string, string> = {
  count_people: "Counted people",
  zone_stats: "Measured times at the areas",
  find_objects: "Looked for objects",
  inspect_people: "Looked at close-ups with blurred faces",
  show_moment: "Checked one moment",
};

export function Chat({ video, onProof }: { video: Video; onProof: (p: Proof) => void }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const end = useRef<HTMLDivElement>(null);
  const here = useRef(true);

  useEffect(() => {
    here.current = true;
    return () => {
      here.current = false;
    };
  }, []);

  useEffect(() => {
    if (turns.length) end.current?.scrollIntoView({ block: "nearest" });
  }, [turns]);

  const ask = async (question: string) => {
    if (busy || question.trim().length < 2) return;
    setBusy(true);
    setText("");
    setTurns((t) => [...t, { question }]);
    const finish = (part: Partial<Turn>) => setTurns((t) => [...t.slice(0, -1), { question, ...part }]);
    try {
      const answer = await call<Answer>(`/videos/${video.id}/ask`, send("POST", { question }));
      finish({ answer });
      if (answer.proof && here.current) onProof(answer.proof);
    } catch (e) {
      finish({ error: (e as Error).message });
      setText((now) => now || question); // so it does not have to be typed again
    }
    setBusy(false);
  };

  return (
    <section aria-label="Questions" className="flex min-h-80 flex-col rounded-lg bg-tile lg:h-[calc(100dvh-7.5rem)] lg:max-h-[52rem]">
      <div className="flex-1 space-y-6 overflow-y-auto p-5" aria-live="polite">
        {!turns.length && (
          <div>
            <h2 className="font-display text-2xl font-bold">Ask about this video</h2>
            <p className="mt-1 text-quiet">Each answer jumps to the moment that proves it.</p>
          </div>
        )}
        {turns.map((t, i) => (
          <div key={i}>
            <p className="font-bold">{t.question}</p>
            {!t.answer && !t.error && <p className="mt-2 text-quiet">Checking the video…</p>}
            {t.error && <p className="mt-2 text-alarm">{t.error}</p>}
            {t.answer && (
              <>
                <p className="mt-2 text-lg leading-snug">{t.answer.answer}</p>
                {t.answer.ai_judgement && <p className="mt-1 text-sm text-quiet">AI judgement from pictures. It can be wrong.</p>}
                <div className="mt-3 flex flex-wrap items-start gap-x-4 gap-y-2">
                  {t.answer.proof && (
                    <button
                      onClick={() => onProof(t.answer!.proof!)}
                      className="rounded-md bg-bottle px-3 py-1.5 text-sm font-bold text-white hover:bg-ink"
                    >
                      Show {t.answer.proof.clock}
                    </button>
                  )}
                  {!!t.answer.steps?.length && (
                    <details className="min-w-0 flex-1 py-1.5 text-sm text-quiet">
                      <summary className="cursor-pointer">How it got this</summary>
                      {t.answer.steps.map((s, k) => (
                        <div key={k} className="mt-2">
                          <p>{DID[s.tool] ?? s.tool}</p>
                          <pre className="mt-1 max-h-52 overflow-auto rounded bg-enamel p-2 text-xs whitespace-pre-wrap">
                            {JSON.stringify(s.result, null, 1)}
                          </pre>
                        </div>
                      ))}
                    </details>
                  )}
                </div>
              </>
            )}
          </div>
        ))}
        <div ref={end} />
      </div>
      <div className="border-t border-line p-4">
        <div className="mb-3 flex flex-wrap gap-2">
          {(video.suggestions ?? DEFAULTS).map((q) => (
            <button
              key={q}
              disabled={busy}
              onClick={() => ask(q)}
              className="rounded-md bg-enamel px-2.5 py-1.5 text-left text-sm hover:bg-line disabled:opacity-50"
            >
              {q}
            </button>
          ))}
        </div>
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            ask(text);
          }}
        >
          <input
            value={text}
            onChange={(e) => setText(e.target.value)}
            maxLength={300}
            aria-label="Your question"
            placeholder="Which table waited longest?"
            className="min-w-0 flex-1 rounded-md border border-quiet bg-tile px-3 py-2.5"
          />
          <button disabled={busy} className="rounded-md bg-ink px-5 font-bold text-white hover:bg-bottle disabled:opacity-50">
            Ask
          </button>
        </form>
      </div>
    </section>
  );
}
