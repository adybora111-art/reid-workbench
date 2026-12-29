import { useEffect, useState } from "react";
import Upload from "./Upload.jsx";

async function api(path, options) {
  const response = await fetch("/api" + path, options);
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}

const clock = (s) =>
  `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const image = (t) => `/api/tracks/${t.id}/image`;
const LABELS = { confirmed: "Confirm", rejected: "Reject", unsure: "Unsure" };

export default function App() {
  const [people, setPeople] = useState({}); // camera -> tracks
  const [camera, setCamera] = useState("");
  // The cameras added to this case, remembered in this browser
  const [inCase, setInCase] = useState(() => {
    try { return JSON.parse(localStorage.getItem("case")) || []; } catch { return []; }
  });
  const [selected, setSelected] = useState(null);
  const [results, setResults] = useState(null);
  const [reviews, setReviews] = useState([]);
  const [error, setError] = useState("");
  const fail = (e) => setError(`${e.message}. Check that the API server is running.`);

  useEffect(() => {
    try { localStorage.setItem("case", JSON.stringify(inCase)); } catch {}
    let current = true; // ignore a slow reply for an older case
    Promise.all(inCase.map((c) => api(`/tracks?camera=${c}`)))
      .then((lists) => current &&
        setPeople(Object.fromEntries(inCase.map((c, i) => [c, lists[i]]))))
      .catch(fail);
    return () => { current = false; };
  }, [inCase]);

  useEffect(() => {
    api("/reviews").then(setReviews).catch(fail);
  }, []);

  function addCamera(name) {
    setError("");
    setInCase((list) => [...new Set([...list, name])]); // new array, so it reloads
    setCamera(name);
    setSelected(null);
  }

  async function deleteCamera() {
    if (!window.confirm(`Permanently delete the saved results for ${camera}?`)) return;
    try {
      await api(`/cameras/${camera}`, { method: "DELETE" });
      const rest = inCase.filter((c) => c !== camera);
      setInCase(rest);
      setCamera(rest[0] || "");
      setSelected(null);
      setReviews(await api("/reviews"));
    } catch (e) {
      fail(e);
    }
  }

  function newCase() {
    setInCase([]);
    setCamera("");
    setSelected(null);
  }

  useEffect(() => {
    setResults(null);
    if (!selected) return;
    let current = true; // ignore a slow reply to an older click
    api(`/search?track_id=${selected.id}&cameras=${inCase.join(",")}`)
      .then((r) => current && setResults(r))
      .catch(fail);
    return () => { current = false; };
  }, [selected]);

  async function decide(candidate, decision) {
    try {
      await api("/reviews", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query_track_id: selected.id, candidate_track_id: candidate.id, decision }),
      });
      setReviews(await api("/reviews"));
    } catch (e) {
      fail(e);
    }
  }

  // The newest decision for a pair wins
  const saved = (t) =>
    reviews.filter((r) => r.query_track_id === selected.id &&
      r.candidate_track_id === t.id).at(-1)?.decision;

  const everyone = Object.values(people).flat();
  const confirmed = selected
    ? everyone.filter((t) => t.id !== selected.id && saved(t) === "confirmed")
    : [];

  return (
    <>
      <header>
        <div className="wrap bar">
          <img src="/logo.svg" alt="" />
          <div className="brand">
            <h1>Re-ID Workbench</h1>
            <p>Cross-camera person search with human review</p>
          </div>
          <dl>
            <div><dt>Cameras</dt><dd>{Object.keys(people).length}</dd></div>
            <div><dt>Person tracks</dt><dd>{everyone.length}</dd></div>
            <div><dt>Confirmed matches</dt><dd>{confirmed.length}</dd></div>
          </dl>
          {inCase.length > 0 && <button onClick={newCase}>New case</button>}
        </div>
      </header>
      <main className="wrap">
        {error && <p className="error" role="alert">{error}</p>}
        <section>
          <h2><i>1</i>Add a camera video</h2>
          <Upload onDone={addCamera} />
        </section>

        <section>
          <h2><i>2</i>Pick a person</h2>
          {inCase.length === 0 && <p>No videos yet. Upload one to see the people in it.</p>}
          <nav>
            {Object.entries(people).map(([name, list]) => (
              <button key={name} aria-pressed={camera === name} onClick={() => setCamera(name)}>
                {name} <span>{list.length}</span>
              </button>
            ))}
            {inCase.includes(camera) && (
              <button className="danger" onClick={deleteCamera}>Delete {camera}</button>
            )}
          </nav>
          <div className="people">
            {(people[camera] || []).map((t) => (
              <button key={t.id} aria-pressed={selected?.id === t.id}
                onClick={() => {
                  setSelected(t);
                  setTimeout(() => document.getElementById("matches").scrollIntoView({ behavior: "smooth" }));
                }}>
                <img src={image(t)} alt={`Person ${t.track_no} on ${camera}`} />
                <small>#{t.track_no} at {clock(t.first_s)}</small>
              </button>
            ))}
          </div>
        </section>

        <section id="matches">
          <h2><i>3</i>Review matches from other cameras</h2>
          {!selected && <p>Pick a person above.</p>}
          {selected && !results && <p className="busy">Searching other cameras</p>}
          {selected && results && results.length === 0 && (
            <p>Upload a second camera video to compare against.</p>
          )}
          {selected && results && results.length > 0 && (
            <>
              <p>
                Closest appearances, not proof of identity. The person may not be
                on any other camera.
              </p>
              <div className="matches">
                <figure className="query">
                  <img src={image(selected)} alt="Selected person" />
                  <figcaption><b>Selected</b><span>{selected.camera} #{selected.track_no}</span></figcaption>
                </figure>
                {results.map((r, i) => (
                  <figure key={r.id} className={saved(r) || ""}>
                    <img src={image(r)} alt={`Candidate ${i + 1}`} />
                    <figcaption>
                      <b>{i + 1}. {r.camera} #{r.track_no}</b>
                      <span>{clock(r.first_s)} to {clock(r.last_s)}</span>
                      <meter min="0" max="1" value={r.score} />
                      <span>Visual similarity {r.score.toFixed(3)}</span>
                      <div className="buttons">
                        {Object.entries(LABELS).map(([d, label]) => (
                          <button key={d} aria-pressed={saved(r) === d} onClick={() => decide(r, d)}>{label}</button>
                        ))}
                      </div>
                    </figcaption>
                  </figure>
                ))}
              </div>
              {confirmed.length > 0 && (
                <>
                  <h3>Sightings you confirmed</h3>
                  <ul className="sightings">
                    {[selected, ...confirmed].map((t) => (
                      <li key={t.id}><b>{t.camera}</b> {clock(t.first_s)} to {clock(t.last_s)}</li>
                    ))}
                  </ul>
                </>
              )}
            </>
          )}
        </section>
      </main>
    </>
  );
}
