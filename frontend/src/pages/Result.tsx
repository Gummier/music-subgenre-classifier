import { useEffect, useRef, useState } from "react";
import { Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Prediction } from "../api/api.ts";

const COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1"];

export function Results({ file, result }: { file: File; result: Prediction }) {
  const { classes, chunks, chunk_seconds, clip_start_seconds, clip_seconds, top } = result;
  const audioRef = useRef<HTMLAudioElement>(null);
  const [audioUrl, setAudioUrl] = useState<string>();
  const [now, setNow] = useState<number | null>(null);        // chunk index under the playhead, if any

  useEffect(() => {
    const url = URL.createObjectURL(file);
    let active = true;

    queueMicrotask(() => {
      if (active) setAudioUrl(url);
    });

    return () => {
      active = false;
      URL.revokeObjectURL(url);
    };
  }, [file]);

  const lowConfidence = top[0].prob < 2 / classes.length;      // chance = 1/5 = 0.2, so the threshold is 0.4

  function onTimeUpdate() {
    const t = (audioRef.current?.currentTime ?? 0) - clip_start_seconds;
    const i = Math.floor(t / chunk_seconds);
    setNow(t >= 0 && i < chunks.length ? i : null);
  }

  const nowLabel =
    now === null ? null : classes[chunks[now].indexOf(Math.max(...chunks[now]))];

  const data = chunks.map((row, i) => ({
    t: i * chunk_seconds,
    ...Object.fromEntries(classes.map((c, j) => [c, row[j]])),
  }));

  return (
    <section>
      <h2>Closest style: {top[0].label}</h2>
      {lowConfidence && (
        <p role="note">Low confidence: no style stands out. The model only knows these five styles and always picks the closest.</p>
      )}

      {top.map((p) => (
        <div key={p.label} style={{ margin: "8px 0" }}>
          <div>{p.label} — {(p.prob * 100).toFixed(1)}%</div>
          <div style={{ background: "#e5e5e5", height: 8, borderRadius: 4 }}>
            <div style={{ width: `${p.prob * 100}%`, height: 8, borderRadius: 4, background: "#4e79a7" }} />
          </div>
        </div>
      ))}

      <h3>What the model analysed</h3>
      <p>
        A {clip_seconds.toFixed(0)}-second excerpt starting at {clip_start_seconds.toFixed(0)} s.
        {now !== null && <> Now playing: <strong>{nowLabel}</strong></>}
      </p>
      <div style={{ position: "relative" }}>
        <img src={result.spectrogram_png} alt="Spectrogram of the analysed excerpt"
             style={{ width: "100%", height: 160, display: "block" }} />
        {now !== null && (
          <div style={{
            position: "absolute", top: 0, bottom: 0,
            left: `${((now * chunk_seconds) / clip_seconds) * 100}%`,
            width: `${(chunk_seconds / clip_seconds) * 100}%`,
            background: "rgba(255,255,255,0.28)", outline: "1px solid #fff",
          }} />
        )}
      </div>

      <audio ref={audioRef} src={audioUrl} controls style={{ width: "100%", marginTop: 8 }}
             onLoadedMetadata={() => { if (audioRef.current) audioRef.current.currentTime = clip_start_seconds; }}
             onTimeUpdate={onTimeUpdate} />

      <h3>Style over time</h3>
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data}>
          <XAxis dataKey="t" unit="s" />
          <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`} />
          <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} />
          <Legend />
          {classes.map((c, j) => <Line key={c} dataKey={c} stroke={COLORS[j % COLORS.length]} dot={false} />)}
        </LineChart>
      </ResponsiveContainer>
    </section>
  );
}