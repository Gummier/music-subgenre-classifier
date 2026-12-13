// backend/src/routes/predict.ts
import { Hono } from "hono";
import { bodyLimit } from "hono/body-limit";

const ML_URL = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
const MAX_BYTES = 25 * 1024 * 1024;
const ALLOWED = [".mp3", ".wav", ".flac", ".ogg"];

export const predict = new Hono();

predict.post(
  "/predict",
  bodyLimit({
    maxSize: MAX_BYTES + 1024 * 1024,                     // multipart overhead
    onError: (c) => c.json({ error: "File too large (max 25 MB)" }, 413),
  }),
  async (c) => {
    const form = await c.req.formData();
    const file = form.get("file");
    if (!(file instanceof File)) return c.json({ error: "A file is required" }, 400);

    const ext = /\.[^.]+$/.exec(file.name)?.[0]?.toLowerCase() ?? "";
    if (!ALLOWED.includes(ext)) return c.json({ error: "Unsupported file type" }, 400);
    if (file.size > MAX_BYTES) return c.json({ error: "File too large (max 25 MB)" }, 413);

    const body = new FormData();
    body.append("file", file, file.name);

    let res: Response;
    try {
      res = await fetch(`${ML_URL}/predict`, {
        method: "POST",
        body,
        signal: AbortSignal.timeout(30_000),
      });
    } catch {
      return c.json({ error: "Prediction service unavailable" }, 502);
    }

    if (!res.ok) {
      const { detail } = (await res.json().catch(() => ({}))) as { detail?: string };
      return c.json({ error: detail ?? "Prediction failed" }, res.status === 400 || res.status === 422 ? 422 : 502);
    }
    return c.json(await res.json());
  },
);