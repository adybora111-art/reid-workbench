# Re-ID Workbench: cross-camera person re-identification

**[▶ Watch the demo video](https://youtu.be/vus5p6KeFd8)** · **[Try the interactive demo](https://adybora111-art.github.io/reid-workbench/)** (precomputed results)

## Quick start (Windows)

1. Install Python 3.12 (from python.org) and Node.js 22.
2. Click **Code → Download ZIP** on this page and extract it.
3. Double-click `start.bat`. The first run takes several minutes and needs internet.
4. Upload videos from two cameras that you are authorised to use.

If Windows Smart App Control blocks PyTorch, the app will not start.

Pick a person seen on one camera and get a ranked list of similar-looking
people from another camera's video. A human confirms or rejects each one.

It ranks **visual similarity**. It does not prove identity and does not use
face recognition.

![Search results on MEVA footage](docs/screenshot.png)

*Footage: [MEVA dataset](https://mevadata.org/), CC BY 4.0.*

## How it works

    video -> RF-DETR Nano (find people) -> ByteTrack (follow them)
          -> OSNet-AIN (512-number embedding per crop, averaged per track)
          -> SQLite -> FastAPI -> React review screen

Matching uses cosine similarity between normalised embeddings. Crops mostly
hidden behind another person are left out of the average.

## Results

### Market-1501 (3,368 queries, 19,732 gallery images)

| Model | Rank-1 | Rank-5 | Rank-10 | mAP |
|---|---|---|---|---|
| Pretrained on MSMT17 (used by the app) | 69.8% | 84.0% | 88.5% | 43.3% |
| Fine-tuned on Market-1501, 30 epochs | 93.7% | 97.6% | 98.5% | 82.9% |

The test identities were not used for training.

### Real footage from other cameras (MEVA)

One person, matched by eye before searching, in both directions:

| Model | Rank of the true match | Score |
|---|---|---|
| Pretrained | 1st and 1st | 0.565 |
| Fine-tuned | 5th and 10th | 0.556 |

**The app keeps the pretrained model.** The large Market-1501 gain did not
carry over to this footage. With one person, this is a warning sign and not
an accuracy measurement.

A search for that person on a camera where no match was seen scored up to
0.585, higher than the true match. The app therefore has no automatic
"same person" or "not present" decision.

## Setup (Windows, CPU)

Needs Python 3.12, Node.js 22 and Git.

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

Download the OSNet weights, then verify and convert them:

    python -c "from huggingface_hub import hf_hub_download as d; d('kaiyangzhou/osnet', 'osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth', local_dir='models')"
    python scripts\convert_weights.py

RF-DETR weights download automatically on first use.

## Run

Window 1, from the project folder:

    .\.venv\Scripts\Activate.ps1
    python -m uvicorn reid.api:app

Window 2:

    cd frontend
    npm install
    npm run dev

With both servers running on your own computer, open `http://localhost:5173`, upload a video for each camera, pick a person and
review the matches. API documentation: `http://127.0.0.1:8000/docs`. These local addresses work only while the app is running; `start.bat` uses `http://127.0.0.1:8000`

## Tests

    python -m pytest -q tests

11 tests cover search order, review rules, duplicate imports and upload
handling. They do not test detection, tracking or model accuracy.

## Limitations

- Relies on appearance: similar or changed clothing causes errors.
- One person can be split into several tracks.
- CPU processing is slow: one 5-minute clip took about 15 minutes to track.
- Upload status is lost if the server restarts.
- No login or delete function. Run it locally only.
- Not built: time/camera-layout filtering, report export, live streams.
- Not a certified forensic tool.

## Data, models and licences

| Item | Terms |
|---|---|
| MEVA video | CC BY 4.0 |
| Market-1501 | Research use; not included here |
| OSNet code and weights (Torchreid) | MIT; weights trained on MSMT17, a research dataset |
| RF-DETR Nano, `trackers` | Apache 2.0 |

`third_party/` holds the OSNet model file from
[Torchreid](https://github.com/KaiyangZhou/deep-person-reid) with its licence.
No videos, datasets or model weights are stored in this repository.

Use only footage you are authorised to process.
