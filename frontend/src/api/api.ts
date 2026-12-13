export type Prediction = {
  classes: string[];
  top: { label: string; prob: number }[];
  probs: Record<string, number>;
  chunks: number[][];            // one row per 3-second chunk, columns in `classes` order
  chunk_seconds: number;
  clip_start_seconds: number;
  clip_seconds: number;
  spectrogram_png: string;       // data URL
};

export async function predict(file: File, signal?: AbortSignal): Promise<Prediction> {
  const body = new FormData();
  body.append("file", file);     // do not set Content-Type yourself; the browser adds the boundary
  const res = await fetch("/api/predict", { method: "POST", body, signal });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.error ?? `Request failed (${res.status})`);
  }
  return res.json();
}