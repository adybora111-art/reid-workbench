import { useEffect, useState } from "react";

export default function Upload({ onDone }) {
  const [job, setJob] = useState(null); // { camera, state, message }
  const busy = job?.state === "running";

  // While a video is processing, ask the server for its status
  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(async () => {
      const response = await fetch(`/api/jobs/${job.camera}`).catch(() => null);
      if (!response?.ok) return;
      const status = await response.json();
      setJob({ camera: job.camera, ...status });
      if (status.state === "done") onDone();
    }, 3000);
    return () => clearInterval(timer);
  }, [busy, job?.camera]);

  async function submit(event) {
    event.preventDefault();
    const form = new FormData(event.target);
    const camera = form.get("camera");
    setJob({ camera, state: "sending", message: "Uploading" });
    try {
      const response = await fetch("/api/upload", { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Upload failed");
      setJob({ camera, ...body });
    } catch (error) {
      setJob({ camera, state: "failed", message: error.message });
    }
  }

  return (
    <form className="upload" onSubmit={submit}>
      <label>Video <input type="file" name="file" accept=".mp4,.avi,.mov,.mkv" required /></label>
      <label>Camera name <input name="camera" pattern="[A-Za-z0-9_\-]{1,20}" required /></label>
      <label>Seconds to process <input type="number" name="seconds" defaultValue="60" min="1" max="3600" /></label>
      <button disabled={busy || job?.state === "sending"}>Upload and process</button>
      {job && (
        <p role="status" className={job.state === "failed" ? "error" : ""}>
          {job.camera}: {job.message}
        </p>
      )}
    </form>
  );
}
