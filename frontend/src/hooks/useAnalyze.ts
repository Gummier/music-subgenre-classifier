import { useCallback, useRef, useState } from "react";
import { predict, type Prediction } from "../api/api.ts";

const MAX_BYTES = 25 * 1024 * 1024;

export type AnalyzeState =
  | { status: "idle" }
  | { status: "loading"; file: File }
  | { status: "done"; file: File; result: Prediction }
  | { status: "error"; message: string };

export function useAnalyze() {
  const [state, setState] = useState<AnalyzeState>({ status: "idle" });
  const abortRef = useRef<AbortController | null>(null);

  const analyze = useCallback(async (file: File) => {
    abortRef.current?.abort();
    if (file.size > MAX_BYTES) {
      setState({ status: "error", message: "File is too large (max 25 MB)." });
      return;
    }
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setState({ status: "loading", file });
    try {
      const result = await predict(file, ctrl.signal);
      setState({ status: "done", file, result });
    } catch (e) {
      if (ctrl.signal.aborted) return;
      setState({ status: "error", message: e instanceof Error ? e.message : "Something went wrong" });
    }
  }, []);

  return { state, analyze };
}