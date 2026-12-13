import { useState } from "react";
import { Results } from "./pages/Result.tsx";
import { useAnalyze } from "./hooks/useAnalyze";

function UploadZone({ onFile, disabled }: { onFile: (f: File) => void; disabled: boolean }) {
  const [over, setOver] = useState(false);
  return (
    <label
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault(); setOver(false);
        const f = e.dataTransfer.files[0];
        if (f && !disabled) onFile(f);
      }}
      style={{ display: "block", padding: 32, textAlign: "center", cursor: "pointer",
               border: `2px dashed ${over ? "#888" : "#ccc"}` }}
    >
      Drop an audio file here, or click to choose (MP3, WAV, FLAC, OGG; up to 25 MB)
      <input type="file" accept=".mp3,.wav,.flac,.ogg,audio/*" hidden disabled={disabled}
             onChange={(e) => {
               const f = e.target.files?.[0];
               if (f) onFile(f);
               e.target.value = "";                 // lets the same file be chosen again
             }} />
    </label>
  );
}

export default function App() {
  const { state, analyze } = useAnalyze();
  return (
    <main style={{ maxWidth: 820, margin: "0 auto", padding: 24 }}>
      <h1>Underground subgenre classifier</h1>
      <p>Upload a song. The model listens to a 30-second excerpt and tells you which of five styles it is closest to.</p>
      <UploadZone onFile={analyze} disabled={state.status === "loading"} />
      {state.status === "loading" && <p>Analysing {state.file.name}…</p>}
      {state.status === "error" && <p role="alert">{state.message}</p>}
      {state.status === "done" && <Results file={state.file} result={state.result} />}
    </main>
  );
}