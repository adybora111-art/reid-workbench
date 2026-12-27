import { useEffect, useState } from "react";
import Upload from "./Upload.jsx";

async function api(path, options) {
  const response = await fetch("/api" + path, options);
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}

const clock = (s) =>
  `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function Person({ track, children }) {
  return (
    <figure>
      <img src={`/api/tracks/${track.id}/image`} alt={`Track ${track.track_no} on ${track.camera}`} />
      <figcaption>
        <b>{track.camera} #{track.track_no}</b>
        <span>{clock(track.first_s)} to {clock(track.last_s)}</span>
        {children}
      </figcaption>
    </figure>
  );
}

export default function App() {
  const [cameras, setCameras] = useState([]);
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [tracks, setTracks] = useState([]);
  const [selected, setSelected] = useState(null);
  const [results, setResults] = useState([]);
  const [reviews, setReviews] = useState([]);
  const [error, setError] = useState("");

  const fail = (e) => setError(`${e.message}. Check that the API server is running.`);

  useEffect(() => {
    api("/cameras").then((list) => {
      setCameras(list);
      setFrom(list[0] || "");
      setTo(list[1] || list[0] || "");
    }).catch(fail);
    api("/reviews").then(setReviews).catch(fail);
  }, []);

  useEffect(() => {
    setSelected(null);
    if (from) api(`/tracks?camera=${from}`).then(setTracks).catch(fail);
  }, [from]);

  useEffect(() => {
    setResults([]);
    if (!selected || !to) return;
    let current = true; // ignore a slow reply to an older click
    api(`/search?track_id=${selected.id}&camera=${to}`)
      .then((r) => current && setResults(r))
      .catch(fail);
    return () => { current = false; };
  }, [selected, to]);

  async function decide(candidate, decision) {
    try {
      await api("/reviews", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query_track_id: selected.id,
          candidate_track_id: candidate.id,
          decision,
        }),
      });
      setReviews(await api("/reviews"));
    } catch (e) {
      fail(e);
    }
  }

  // The newest decision for this pair wins
  const saved = (candidate) =>
    reviews.filter((r) => r.query_track_id === selected.id &&
      r.candidate_track_id === candidate.id).at(-1)?.decision;

  const cameraMenu = (label, value, onChange) => (
    <label>
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {cameras.map((c) => <option key={c}>{c}</option>)}
      </select>
    </label>
  );

  return (
    <main>
      <header>
        <h1>Re-ID Workbench</h1>
        {cameraMenu("Find a person from", from, setFrom)}
        {cameraMenu("Search in", to, setTo)}
      </header>
      <Upload onDone={() => api("/cameras").then(setCameras).catch(fail)} />
      {error && <p className="error" role="alert">{error}</p>}

      <section className="results">
        {!selected ? (
          <p>Choose a person below to see possible matches.</p>
        ) : (
          <>
            <p>
              These are the closest appearances, not confirmed matches. The person
              may not be on {to} at all, so compare each picture yourself.
            </p>
            <div className="row">
              <div className="query"><Person track={selected} /></div>
              {results.map((r) => (
                <Person key={r.id} track={r}>
                  <span>Similarity {r.score.toFixed(3)}</span>
                  <div className="buttons">
                    {["confirmed", "rejected", "unsure"].map((d) => (
                      <button key={d} aria-pressed={saved(r) === d} onClick={() => decide(r, d)}>
                        {{ confirmed: "Confirm", rejected: "Reject", unsure: "Unsure" }[d]}
                      </button>
                    ))}
                  </div>
                </Person>
              ))}
            </div>
          </>
        )}
      </section>

      <h2>People tracked on {from}</h2>
      <div className="grid">
        {tracks.map((t) => (
          <button key={t.id} className="pick" aria-pressed={selected?.id === t.id} onClick={() => { setSelected(t); window.scrollTo(0, 0); }}>
            <Person track={t} />
          </button>
        ))}
      </div>
    </main>
  );
}
