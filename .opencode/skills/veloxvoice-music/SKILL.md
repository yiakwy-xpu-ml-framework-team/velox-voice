---
name: veloxvoice-music
description: Support and extend the VeloxStudio Transcription algorithm in VeloxVoice. Use for VeloxStudio Transcription, studio-mode music-server work, multi-track score/TAB/drum notation rendering, source separation, lyrics/LRC, benchmark/regression, and demo debugging.
---

# VeloxVoice music

This repo is a JIT-kernel ASR/music server, not a general model zoo. Keep
third-party demo tools outside the JIT tree unless we have optimized them.
See [model placement](references/model-placement.md) before adding a model.

## Current scheme (2026-12)

- Repo: VeloxVoice. Algorithm: VeloxStudio Transcription algorithm (`engine=studio`).
- Studio stems: `htdemucs_6s` (default; `VELOX_DEMUCS_MODEL` defaults to it).
- Piano: ByteDance only the `piano_bytedance` comparison baseline; not main algorithm.
- Lanes: SheetSage2/MERT-v2 + harmonic-comb guitar/bass + TCN drums.
- MUSDB 4-stem: `fusion_4stem` = Mel-Band RoFormer vocals + htdemucs on instrumental.
- Weights: default root `<repo>/data/model/music` (`VELOX_MUSIC_MODEL_ROOT`); manifest/download/training in `data/model/music/README.md`; pre-start `scripts/check_music_models.py` auto-downloads required weights.
- Env: `VENV_PY`, optional `MODEL_DIR` (ASR), path overrides only; no host paths.
- Benchmarks: `benchmark/studio/README.md`, `BENCHMARK_REPORT_EN.md`, `SOTA_REFERENCES.md`, `regression_gate.py`.

## Environment (defaults under `data/model/music`)

No machine-specific paths are hard-coded. All music weights default to
`<repo>/data/model/music` (override with `VELOX_MUSIC_MODEL_ROOT`). Manifest,
licences, training and manual download commands: `data/model/music/README.md`.

```bash
# Python env built from this repo's requirements/ (see "How to build" below)
export VENV_PY=/path/to/venv/bin/python

# Optional overrides (defaults shown):
# export VELOX_MUSIC_MODEL_ROOT="$PWD/data/model/music"
# export MUSIC_MODEL_DIR="$VELOX_MUSIC_MODEL_ROOT/SheetSage2"
# export BASE_MODEL_DIR="$VELOX_MUSIC_MODEL_ROOT/MERT-v2-FullSong"
# export VELOX_DRUM_TCN_CHECKPOINT="$VELOX_MUSIC_MODEL_ROOT/drum_onset_tcn.pt"
# export VELOX_ROFORMER_MODEL_DIR="$VELOX_MUSIC_MODEL_ROOT/separators"
# export VELOX_PIANO_CHECKPOINT="$VELOX_MUSIC_MODEL_ROOT/piano_transcription/note_pedal.pth"

# Optional: WeNet Style Conformer ASR checkpoint directory; omit/empty for music-only mode
export MODEL_DIR=/path/to/asr_checkpoint

# Optional: VELOX_DEMUCS_MODEL defaults to htdemucs_6s (VeloxStudio 6-stem);
# set htdemucs_ft only for legacy 2-stem fallback
```

How to build the Python environment and provision weights:

```bash
python3 -m venv /path/to/venv
/path/to/venv/bin/pip install -r requirements/requirements-cuda.txt   # or requirements/requirements-mlx.txt
/path/to/venv/bin/pip install -r requirements/server.txt
/path/to/venv/bin/pip install -r requirements/vocal-separation.txt
# Core weights: checks + auto-downloads missing SheetSage2, MERT-v2, htdemucs_6s
"$VENV_PY" scripts/check_music_models.py
# Optional: Mel-Band RoFormer / fusion_4stem / htdemucs_ft / ByteDance piano
/path/to/venv/bin/pip install --no-deps audio-separator==0.48.0
/path/to/venv/bin/pip install -r requirements/audio-separator.txt
"$VENV_PY" scripts/check_music_models.py --all
```

`scripts/check_music_models.py` also checks `drum_onset_tcn.pt` (self-trained;
see `data/model/music/README.md`; downloaded from `VELOX_MUSIC_MODELS_HF_REPO`
once uploaded) and warns if missing (band-flux fallback). `--no-download`
checks only; `--verify-hashes` deep-verifies existing files.

## Start and reach the server

Preferred launcher (runs the weight pre-flight check automatically):

```bash
# VELOX_DEMUCS_MODEL defaults to htdemucs_6s (VeloxStudio 6-stem); htdemucs_ft is only legacy 2-stem fallback.
VENV_PY="$VENV_PY" bash scripts/run_music_server.sh
```

Manual equivalent (weights already under `data/model/music`):

```bash
cd /path/to/velox-voice
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
"$VENV_PY" -m uvicorn \
  launch_music_server:app --host 0.0.0.0 --port 8000
```

`MODEL_DIR` is optional. Setting it loads WeNet ASR as well; leaving it empty
is music-only and the ASR tab must show a confirmation modal, not silently
switch tabs.

**Reachability:** `localhost:8000` only works on the host that runs the server.

From another machine use the host LAN IP (currently `$YOUR_GPU_IP`) or the
Tailscale IP (`$YOUR_TAILSCALE_IP`), or forward the port:

```bash
ssh -N -L 8000:127.0.0.1:8000 <user>@$YOUR_GPU_IP
# then http://localhost:8000/client works on the client
```

Check: `curl -s http://127.0.0.1:8000/healthz` -> `"music": true`,
`"asr": false` on a music-only server.

## Demo flow

1. `POST /v1/audio/music/upload` (multipart `file`) -> `upload_id` / `session`
   (12-hex; identical audio is SHA-256 deduped and reuses the session).
2. `POST /v1/audio/music/transcriptions` with `upload_id` and
   `engine=sheetsage|piano|guitar|studio|piano_bytedance` (default `sheetsage`).
   Web selector:
     - `sheetsage` : "Piano (SheetSage 2)" (default),
     - `guitar` : "Guitar (SheetSage 2 + Tab)",
     - `studio` : "Studio (Piano / Guitar / Bass / Drum)",
     - `piano_bytedance` : "Piano (Bytedance PianoTranscription)" (comparison baseline only).
   `piano` is an API alias of `sheetsage`.
3. Engine behavior:

| Engine | `staff_mode` | Artifacts / main payload | Notes |
| --- | --- | --- | --- |
| `sheetsage` / `piano` | `sheet` | `sheet_staff.abc`, `sheet_staff_events.json` | SheetSage2 lead sheet; `piano` is alias of `sheetsage`; legacy `mode=a`/`mode=b` only reads old A/B artifacts: A = ByteDance CRNN (`piano_A_staff.abc`, `piano_A_synth.wav`), B = SheetSage2 Ins + generated LH/Bass (`piano_B_staff.abc`, `piano_B.wav`) |
| `guitar` | `guitar` | `guitar_staff.abc`, `guitar_tab.json`, `guitar_events.json`; returns `guitar_tab_url` + `studio` summary | 6-line TAB default, ABC/TAB toggle; reuses cached SheetSage `result.json`/`playback.json` |
| `studio` | `studio` | `studio_staff.abc`, `studio_tracks.json`, `studio_drums.json`; returns `studio` payload (`tracks_url`, `drums_url`, `drum_stems`, `drum_kit`, `sources`, `classification`, `stems`, `bpm/meter/key/bars/duration/context/counts`) + top-level `drum_kit`/`drum_stems` | VeloxStudio Transcription via `build_studio_bundle(run_stems=True)`; `htdemucs_6s` + SheetSage2 Ins + harmonic-comb guitar/bass + TCN drums |
| `piano_bytedance` | `piano_bytedance` | `piano_bytedance_staff.abc` + comparison files; returns `comparison`, `comparison_url`, `validated_notes_url`, `bytedance_first=true` | comparison baseline only; ByteDance CRNN first, then `finish_piano_bytedance` validates disagreements with SheetSage via harmonic-comb evidence |
4. Response contains `staff_url`, `staff_mode`, `session`, `audio_url`,
   `midi_files`, `piano_wavs`, `processing`, `abc`, `num_events`, engine
   payloads. `view` (`scroll_staff` / `piano_staff` / `studio_staff`) is a
   legacy UI hint kept for compatibility; current client ignores it and embeds
   `/piano-staff?session=...&mode=<staff_mode>` iframe in the score card in
   place; no redirect.
5. `GET /piano-staff/data?session=...&mode=a|b|sheet|guitar|studio|piano_bytedance[&guitar=tab|staff]`:
   - `a|b|sheet`: `duration`, `tempo`, `meter`, `key`, `bars`, `bar_seconds`,
     `measures`, `parts` (each with `events`), `abc`, `audio_url`, `metrics`.
   - `guitar`: adds `tab` (`guitar_tab.json`).
   - `studio`: adds `lanes` (`vocal`, `piano_r`, `piano_l`, `guitar`,
     `electronic`, `bass`), `drums` (`studio_drums.json`), `stems`
     (`htdemucs_6s` stem URLs), `chords`.
   - `piano_bytedance`: comparison artifacts.
6. Staff page:
   - `a|b|sheet`: one long SVG row with up to four staves (`Vocal`, `RH`, `LH`,
     `Bass`); `Vocal` only when recognized vocal notes exist. `a|b` are
     legacy A/B comparison views (old `engine=piano` run_bundle); `sheet` is
     current SheetSage2 staff. A = ByteDance CRNN piano transcription; B =
     SheetSage2 Ins + generated LH/Bass (`piano_B.wav`);
     sheet = Vocal + RH/LH/Bass against original audio. Generated RH/LH/Bass
     are arrangement, not full accompaniment recognition. **Bass line details**
     table lists time/bar/note/chord/role (`bass_details`).
   - `guitar`: 6-line TAB default; ABC/TAB toggle; same scrolling playhead,
     x-based highlight, sustain lines, click-to-audition, string vibration.
   - `studio`: fixed left track-label buttons; drum label exposes 5 sub-lane
     buttons (`kick/snare/open_hat/closed_hat/crash`) with counts that dim the
     other lanes/audition that voice. No Solo bar. Guitar is 6-line TAB above
     the ABC staff by default (`guitar=tab` excludes Guitar from ABC;
     `guitar=staff` keeps full ABC); Vocal/Piano/Bass/Electronic are ABC rows;
     Drums render 5-line notation from `studio_drums.json`. Chords + current ->
     next harmony chip (`#harmonyInfo`). Guitar TAB shows note-name chips,
     sustain lines/end ticks; guitar/bass audition is Karplus-Strong (long
     sustain) with vibrating-string animation; drums use 5 synth voices.
     `#scoreTitle` for Studio is `🎹 Studio` + 4 mute buttons
     (Piano/Guitar/Bass/Drums): client posts `velox-staff-mute` to the iframe,
     staff switches mixed audio to synchronized stem `<audio>` and reports
     `velox-staff-mute-state`; mute resets on mode load. Progress overlay
     covers download/render/postprocess.
   - Shared notation/playback rules: black by default; only notes within 14 px
     of the cursor glow while actually playing (melody = Vocal if present else
     RH green; RH light blue, LH light violet, Bass amber); pausing clears glow;
     played notes are gray-black (`#374151`), `.past` wins. Click any note/chord
     to select + audition via WebAudio (selected note pulses in lane color,
     fills `noteInfo`; works in every mode including generated LH/Bass).
     Highlight is x-based at cursor, not raw event windows. Cursor playhead is
     full-height line + top arrow pinned at half viewport; staff scrolls left
     after. Anchors use real `playback.json` measure bounds/notehead x;
     `reflowAbcTimeLayout()` gives a linear 2-anchor time map (constant cursor
     speed; do not restore per-onset anchors). Lane legend shows palette +
     "默认黑色 · 播放过灰黑".
7. Reopen with `/client?tab=music&session=<id>` (recent badges show
   SheetSage 2 / Guitar / Studio / Bytedance Piano; selector restores from
   `staff_mode`).

## Session persistence and IDs

Sessions live in `output/music_sessions` by default (env
`VELOX_MUSIC_OUTPUT_DIR` can point at another persistent volume). Never
default to `/tmp`; that is what lost sessions across reboots in the first
place. The upload/transcribe response returns both `session` and `upload_id`
(they are the same 12-hex id), and the web client shows it in the Session row
with Copy/Bookmark plus a searchable "Recent music sessions" panel.

- List persisted sessions: `GET /v1/audio/music/sessions?limit=30`.
- Identical audio is deduplicated by SHA-256: uploading it again returns
  `reused: true` and the existing session instead of creating a duplicate.
- `session_meta.json` stores the original filename/hash/created_at.
- Legacy `/tmp/veloxvoice_music_output` sessions are migrated with
  `scripts/migrate_music_sessions.py` (copies dirs, writes session_meta,
  builds `_index.json`).
- Reopening a session sets `musicUploadedId` so the user can re-run
  transcription with another engine without re-uploading.
- **Dynamic vocal detection:** `build_sheet_staff` reads `playback.json` and
  includes `Vocal` only when the recognized Vocal track has notes. A vocal
  song becomes 4 staves (`Vocal/RH/LH/Bass`); an instrumental stays
  `RH/LH/Bass`. Do not hardcode the lane count.
- **Session artifacts are runtime data, not in git:** `output/music_sessions/`
  (or `VELOX_MUSIC_OUTPUT_DIR`) holds uploads, stems, playback, staffs,
  `lyrics.json`, and `_index.json`. The GitHub tree ships none of them; fresh
  clones have no session IDs, cached stems, or timing baselines. Create your own
  sessions by uploading audio.
- Validate with fresh uploads, not fixed session IDs: vocal upload -> 4 parts;
  instrumental upload -> 3 parts; `studio` -> lanes + drums; `guitar` -> TAB;
  `piano_bytedance` -> comparison files. Re-running an engine on the same
  session reuses `result.json`/`playback.json` instead of re-running SheetSage2.

**Lyrics provenance:** timed lyrics may come from `lrclib` or an uploaded
`.lrc`; check `lyrics_source` (not ASR). A music-only server has `asr: false`,
so the Demucs job returns `stems_only` and no ASR text. The UI prints
"Timed lyrics source: LRCLIB (not ASR)" / "uploaded .lrc (not ASR)". Do not
claim ASR-generated lyrics until a timestamped ASR path is actually wired.

### Key endpoints

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/audio/music/upload` | save uploaded song |
| `POST /v1/audio/music/transcriptions` | transcribe: `engine=sheetsage|piano|guitar|studio|piano_bytedance` |
| `GET /v1/audio/music/session/{id}` | reopen artifacts + `staff_url` |
| `GET /v1/audio/music/sessions` | persisted session list (title/id/stems/lyrics source) |
| `GET /piano-staff?session=&mode=&embed=1` | scrolling staff page |
| `GET /piano-staff/data?session=&mode=` | ABC/events/sheet + `tab`/`lanes`/`drums`/`chords` payloads |
| `GET /i18n.js` | shared language loader (`?lang=en|zh`, localStorage) |
| `GET /i18n/en.md`, `/i18n/cn.md` | UI dictionaries (markdown tables) |
| `GET /piano-view/audio/{mode}?session=` | original (a/sheet) or `piano_B.wav` |
| `POST /v1/audio/music/lyrics` | start Demucs (+ ASR if loaded) |
| `GET /v1/audio/music/lyrics/{id}` | poll stems/lyrics/timed lines |
| `POST /v1/audio/music/lyrics/{id}/lrc` | attach user timed lyrics |
| `POST /v1/audio/music/stems` | async 2/4/6-stem job (`session`, `model`, `force`; default `htdemucs_6s`) |
| `GET /v1/audio/music/stems/{id}?model=` | poll stem job/status/cache |
| `GET /v1/audio/music/score/{id}/stems/{model}/{file}` | download one stem |

## Stem jobs for remote clients

`/v1/audio/music/stems` is the stable contract for VeloxForge and other
remote agents; they must not run Demucs or modify this repo themselves.

- Models: `htdemucs_6s` -> `drums`, `bass`, `other`, `vocals`, `guitar`,
  `piano`, `instrumental` (default, VeloxStudio 6-stem); `fusion_4stem` ->
  `drums`, `bass`, `other`, `vocals` (Mel-Band RoFormer vocals + htdemucs on
  instrumental; MUSDB 4-stem); `mel_band_roformer` -> `vocals`,
  `instrumental` (best singing quality, MIT checkpoint); `htdemucs_ft` ->
  `vocals`, `instrumental` (legacy fast 2-stem fallback). Reject anything else
  with 400.
- `POST` takes multipart `session`, optional `model`, optional `force`
  (default false). It returns `{"status":"started"}` immediately, or the
  finished payload with `cache_hit: true` when the cached job is complete.
  `force=true` deletes and reruns `stems/<model>/`.
- `GET` returns `idle`, `started`/`running`/`separating`, `done`, `stale`
  (marker says done but files are missing; rerun), `error`, or `unavailable`
  (Demucs/RoFormer dependency or weights missing). Poll every 1-2 s; long
  audio takes seconds, not minutes.
- Done payload keys: `status`, `session`, `model`, `duration`,
  `sample_rate` (44100), `separation_seconds`, `cache_hit`, `sources`,
  `stems` (name -> absolute-path URL), optional `stage_seconds` for
  `fusion_4stem`. Preserve these names; additive changes only.
- `htdemucs_6s` derives `instrumental.wav` as the sum of
  `drums+bass+other+guitar+piano` (peak-normalized to 0.98). It does not
  include vocals. `mel_band_roformer` maps its native `other` stem to
  `instrumental.wav`; `fusion_4stem` outputs direct 4-stem `other`.
- Storage: `output/music_sessions/<session>/stems/<model>/` plus
  `stems/<model>.json`; `_demucs_work_stems/`, `_roformer_work/` and
  `_fusion_work/` are removed after each run. `GET /v1/audio/music/session/<id>` exposes a
  per-model `stems` map.
- Recommended integration: `studio` mode uses `htdemucs_6s`; for 4-stem MUSDB
  use `fusion_4stem`; `mel_band_roformer` is optional best vocal 2-stem;
  `htdemucs_ft` is legacy fallback only.
- Reference separation timings on GB10 (hardware/load dependent):
  30 s audio — Mel-Band ~3.9 s, `htdemucs_6s` ~2.4 s, `htdemucs_ft` ~6.2 s;
  120 s — ~7.7 s / 5.9 s / 14.3 s; 343.6 s — ~20.3 s / 15.3 s (ft not measured).
  Disk for 343.6 s stereo 44.1 kHz: `htdemucs_6s` writes 7 stems × ~87 MB
  (PCM_24) ≈ **610 MB/session**; Mel-Band 2-stem writes ~58 MB per stem
  (PCM_16) ≈ **116 MB/session**.
- Mel-Band provisioning (needed by `mel_band_roformer` and `fusion_4stem`;
  not needed for default `htdemucs_6s`): run
  `bash scripts/fetch_roformer_models.sh` (or
  `check_music_models.py --all`) — downloads
  `vocals_mel_band_roformer.{ckpt,yaml}` (~871 MiB) into
  `<repo>/data/model/music/separators` (override `VELOX_ROFORMER_MODEL_DIR`),
  SHA-256 verified. Install runtime: `pip install --no-deps
  audio-separator==0.48.0` + `pip install -r requirements/audio-separator.txt`.
  Keep `rotary-embedding-torch==0.6.1` (0.7+ returns silent vocals).
  The script also creates `download_checks.json`: `audio-separator` looks for
  it on raw.githubusercontent.com at first load, which is slow/blocked on some
  hosts and can look like a hang.

## Vocal separation and lyrics

- Adapter: `tools/music/separate_vocals.py`; default `htdemucs_6s` (matches
  VeloxStudio 6-stem); `htdemucs_ft` is optional legacy 2-stem fallback. The
  legacy lyrics lane outputs `vocals.wav`, `instrumental.wav`, `vocals.model`
  in the session directory. The `/stems` lane outputs under
  `stems/<model>/` with its own marker and never touches the legacy files.
- The lyrics lane runs automatically after transcription and on session
  reopen. On a music-only server it returns `status: done`, `stems_only: true`,
  and `vocals_url`/`instrumental_url`; the UI shows players/downloads.
- If timed lyrics already exist, separation still runs when stems are missing;
  the job preserves `lines`/`source` in every status payload.
- LRC upload preserves existing stem URLs.
- `lyrics.json` must preserve existing `lines`/`source` when a separation
  rerun returns `stems_only`. Never let the stems-only payload replace timed
  lyrics.
- Validate stems + timed lyrics with any fresh vocal session; instrumental
  inputs may legitimately have a near-silent vocal stem.
- Do not treat `vocals.wav` / `instrumental.wav` / `piano_*.wav` as the
  original song. `_original_audio_files` and `piano_engine.is_original_audio`
  exclude derived stems; keep that invariant.

## Internationalization

The client and staff pages share `templates/i18n.js` and the markdown
dictionaries `templates/i18n/en.md` / `cn.md`. The top-right `EN/中文` switch
sets `?lang=` and persists the choice in `localStorage`; the client propagates
the language to the embedded staff iframe. Any new user-visible string must be
added to both dictionaries, preferably via `data-i18n`/`data-i18n-placeholder`
or `VeloxI18n.t(key, vars)`. Keep product names (`SheetSage2`, `Piano A/B`),
note names, BPM/RTF/DTW and lane abbreviations (Vocal/RH/LH/Bass) unchanged.
Default language is Chinese; the engine selector defaults to `sheetsage`
(label `Piano (SheetSage 2)`).

## Model placement policy

- **External / demo / not yet optimized:** `tools/music/`, optional
  requirements (`requirements/vocal-separation.txt`,
  `requirements/audio-separator.txt`), weights in the external model cache.
  This is where Demucs, Mel-Band RoFormer and BS-RoFormer belong today.
- **First-party optimized:** `veloxvoice/models/<name>/` for model code and
  `veloxvoice/kernels/csrc/dgx/` for GB10 kernels. Only move a model here after
  the JIT/optimized implementation and quality/speed gates exist.
- **First-party music DSP / orchestration (reference, CPU NumPy):**
  `veloxvoice/audio/music/` (`studio_engine.py`, `harmonic_comb.py`,
  `piano_engine.py`, `music_*.py`).  Pure NumPy/SciPy paths are portable to
  all targets; hot loops can be promoted to JIT kernels later without moving
  the orchestration layer.
- **Generic speech / full-duplex audio:** `veloxvoice/audio/` top level
  (`features.py`, `frontend_torch.py`, `frontend_mlx.py`, `text_tokenizer.py`,
  `vad_energy.py`). Keep music-only code out of this layer so duplex speech
  can grow independently.
- **Reference small model (not yet promoted):** `tools/music/drum_model.py`
  is eager PyTorch (CUDA/MPS/CPU) with no JIT/MLX backend yet; promotion
  requires `veloxvoice/models/studio/` + parity/speed gates. Device selection
  must use `veloxvoice.runtime.device.resolve_torch_device` (never hardcode
  `cuda`).
- **Weights:** never commit checkpoints or stems. Record revision/hash in a
  manifest; use an external models root.
- Full policy and promotion checklist:
  [references/model-placement.md](references/model-placement.md).

## Validate before claiming success

Use [references/validation.md](references/validation.md). Minimum:

```bash
curl -s http://127.0.0.1:8000/healthz
curl -sS -F "file=@test_data/music/Through the Shifting Light.mp3" \
  http://127.0.0.1:8000/v1/audio/music/upload
```

Then transcribe with each changed engine and fetch `/piano-staff/data`:
- `sheetsage`/`piano`: `mode=sheet|a|b`, three staves + no `Vocal` for
  instrumental, one SVG row, cursor/playhead checks, readyState 4, stop/replay.
- `guitar`: `mode=guitar`, 6-line TAB payload/ABC toggle.
- `studio`: `mode=studio`, lanes + `drums` + `chords` + `stems`; TAB/staff
  toggle; 5-line drum staff; mute buttons sync stems; no Solo bar; linear
  cursor speed.
- `piano_bytedance`: comparison artifacts only (`piano_bytedance_staff.abc`).
For lyrics, run the Demucs job and confirm stems play and LRC/active line stays
in sync via iframe postMessage. Targeted tests:
`pytest tests/test_studio_engine.py tests/test_harmonic_comb.py tests/test_music_staff_api.py tests/test_frontend.py -q`
(25 passed) and `python benchmark/studio/regression_gate.py` (10/10).

## Known pitfalls

### A. Environment / deployment

- `localhost` on a laptop is not the DGX host; use LAN/Tailscale/SSH tunnel.
- Demucs 4.1.x needs `sphn` (aarch64 build can hang); pin 4.0.1.
- Recent torchaudio `save()` needs torchcodec; `separate_vocals.py` patches
  it with soundfile. Do not remove that patch.
- The music-only server has `vx is None`; do not call ASR unconditionally.
- SheetSage2 can hit `CUDA error: device-side assert triggered` after many
  sequential fresh requests or under GPU contention; restart the server and
  resume (`eval_guitarset.py --resume`); long (>300 s) audio has been
  validated with restart/resume.

### B. Separation models / weights

- Remote agents (VeloxForge) consume `/v1/audio/music/stems`; they must not
  run Demucs, edit this repo, or commit here. Contract changes go through this
  repo first (additive fields only); default model `htdemucs_6s`, plus
  `fusion_4stem` for 4-stem.
- Do not treat `htdemucs_6s`'s `instrumental.wav` as a Demucs source: it is
  our sum of `drums+bass+other+guitar+piano`. If Vocal quality matters, use
  `mel_band_roformer` (or `fusion_4stem`) and prefer its `vocals.wav`.
- Do not use Inworld Voice Isolator v1 as a music vocal separator: it is a
  speech denoiser, removes most singing, outputs mono 48 kHz, and had the
  worst bleed in our 2026-11-27 test. It is only a candidate for ASR
  pre-filtering on spoken/noisy material.
- `audio-separator`'s RoFormer path is sensitive to
  `rotary-embedding-torch`: 0.7+ loaded but returned a silent vocal stem.
  Keep the pinned 0.6.1 and verify the vocal stem is non-silent after any
  dependency change.

### C. Data / API contracts

- Do not exclude original audio by a broad `piano_` / `vocals` prefix:
  test uploads are legitimately named `piano_theme_melody.wav`. Exclude the
  exact generated names (`vocals.wav`, `instrumental.wav`,
  `piano_A_synth.wav`, `piano_B.wav`, `piano_mix/vocal/instrumental.wav`,
  `no_vocals.wav`).
- Do not describe LRCLIB/LRC lines as ASR output. Check `lyrics_source` in
  `GET /v1/audio/music/sessions` and the UI source label.
- `bass_details` is a UI explanation, not a new audio stem. Regenerating the
  staff (version 7) is required after changing the generation rules.

### D. Staff / UI

- The embedded staff is an iframe that owns its audio; lyrics sync via
  `postMessage` (`velox-staff-state`). Do not reintroduce a second playing
  audio element.
- Do not drop the Vocal staff when a song actually has recognized vocal notes;
  conversely, do not render an empty Vocal staff for an instrumental track.
- For vocal songs, do not leave RH empty or push every generated chord into
  LH. `with_rh=True` adds the high C4-C5 chord layer; LH is mid-register,
  Bass is root/fifth. The Bass details table must stay in sync.
- Do not permanently color the notation. Default noteheads are black; the
  bright per-track color + glow is only for `.playing` while `audio.paused`
  is false, and `.past` must be gray-black (`#374151`). Pausing must remove
  `.playing` (no glow at a paused cursor); `updateHighlights` must toggle both
  classes, and `clearHighlights` must remove both on stop/replay/mode switch.
- Playback highlight is derived from the cursor x (`xAtTime`) and a 14 px
  window, not event start/end. This is intentional: quantized bar positions
  and performance-time note events can be seconds apart. The moment a note is
  left of the cursor it must be `.past`; never keep it `.playing`.
- Click-to-audition must work in every staff mode. Keep `groupMeta` populated
  for *all* `.abcjs-note` groups (including tie continuations), fall back to
  backend `event.pitches` because ABCJS leaves `midiPitches` empty in this
  render configuration, and never require the generated LH/Bass to exist in
  the audio mix. Selected notes use the lane `--play-color`/`--play-glow`.
- UI strings: add new keys to both `templates/i18n/en.md` and `cn.md`; the
  `EN/中文` switch must preserve `session` and `lang` parameters. Do not
  hardcode new Chinese/English UI text in the templates.

## Recursive self-improvement

After any music-lane change:

1. Update this skill or its references with the new command/endpoint/pitfall.
2. Add or update a regression check in `tests/` or the validation reference.
3. Record the actual command output (timings, session ids) in the change note.
4. Keep third-party weights and generated stems out of git.
5. If a model becomes genuinely optimized, update the placement table and
   promotion checklist; do not leave stale "tool" paths in the skill.

Related global skill for song generation/covers (different repo):
`yue2-music`. This repo owns the recognition/score/stem demo, not YuE2
generation.

## Studio engine (VeloxStudio, 2026-12)

### Scope & engines

- `veloxvoice/audio/music/studio_engine.py` is the VeloxStudio multi-lane
  orchestration engine (`piano_engine.py` stays intact); `harmonic_comb.py` is
  the CPU NumPy DSP reference; `tools/music/drum_model.py` is the reference
  eager-PyTorch drum TCN (pending optimized multi-end backend).
- `/v1/audio/music/transcriptions` engines: `sheetsage`, `piano` (SheetSage
  alias), `guitar`, `studio`, `piano_bytedance`.

### Studio pipeline

- **Stems:** `studio` runs `htdemucs_6s` (cached under
  `output/music_sessions/<id>/stems/htdemucs_6s`).
- **Piano/guitar split:** classifies SheetSage Ins into RH piano vs acoustic
  guitar with stem energy + harmonic salience.
- **Bass/guitar/electronic:** transcribes bass/guitar stems with
  `harmonic_comb`; keeps Demucs `other` as the electronic lane.
- **Drums:** `tools/music/drum_model.py` TCN (weights
  `data/model/music/drum_onset_tcn.pt`, trainer
  `tools/music/train_drum_tcn.py`) into 5 lanes
  (`kick/snare/closed_hat/open_hat/crash`) with band-flux fallback;
  bleed/dedupe/weak-hit postprocess (tight 15 ms grid snap only).
- **Piano path:** SheetSage2 Ins is the studio path; ByteDance
  `PianoTranscription` (`data/model/music/piano_transcription/note_pedal.pth`,
  16k mono) is only the
  `piano_bytedance` comparison baseline (`piano_bytedance_comparison.json`,
  `piano_bytedance_notes.json`).

### harmonic_comb parameters (`veloxvoice/audio/music/harmonic_comb.py`)

- 4096-point comb tops with cached harmonic tables, batched onset FFT,
  cumulative-sum salience; `note_evidence` for RMS filter / `piano_bytedance`
  checks.
- **Guitar:** top_k=4, extra_conf=0.80, onset flux >= 0.20, skip octave-ghost
  candidates, <=2 notes/onset.
- **Bass:** top_k=1, flux >= 0.15.
- **`assemble_guitar_raw_notes`:** keeps guitar-stem notes first; accepts
  SheetSage Ins only with local guitar-stem RMS >= 1.0x.
- **Raw limits:** guitar max_onsets=1200 / max_notes=1200 (raw cap 1500);
  bass max_onsets=900 / max_notes=1500.

## Studio staff & UI (2026-12-18)

### Modes, artifacts & cache

- `piano_staff.html` supports modes `a`, `b`, `sheet`, `guitar`, `studio`,
  `piano_bytedance`.
- **`mode=guitar`:** defaults to 6-line guitar TAB (from `guitar_tab.json`
  via `GET /piano-staff/data?session=...&mode=guitar` `tab` payload) with
  `ABC` / `TAB` switch buttons in the modebar; TAB keeps the same scrolling
  playhead, x-based highlight and click-to-audition as ABC.
- **Metadata files:** `guitar` → `guitar_events.json` (not
  `guitar_staff_events.json`); `studio` → `studio_staff_events.json`;
  `piano_bytedance` → `piano_bytedance_staff_events.json`.
- **Cached engine switch:** re-running `guitar`, `studio`, or
  `piano_bytedance` on an already transcribed session reuses `result.json` +
  `playback.json` instead of re-running SheetSage2
  (`processing.cached_transcription: true`). On a 146.7 s local session, the
  guitar switch went from 3.68 s server (20 s browser) to 0.021 s server /
  0.02 s UI.
- **Reopen:** `session_meta.json` records `last_engine` / `last_staff_mode`;
  without that marker, reopen picks the newest staff artifact (older sessions
  with both `sheet_staff.abc` and `guitar_staff.abc` reopen as guitar after
  the switch). `/piano-staff` sends `Cache-Control: no-store`.

### Studio mode rendering (`mode=studio`)

Each recognized lane renders as its own track.
`GET /piano-staff/data?...&mode=studio` returns full `drums` + `lanes` +
`stems` payloads.

| Lane | Rendering | Data / notes |
| --- | --- | --- |
| Guitar | Default 6-line TAB track above ABC staff; toggle `guitar=tab` / `guitar=staff` via Studio modebar (`GET /piano-staff/data?...&mode=studio&guitar=tab` or `...&guitar=staff`). With `guitar=tab`, ABC staff excludes the Guitar voice (no duplicate); `guitar=staff` keeps the original full ABC. | `studio_tracks.json` `lanes.guitar` (`string` / `fret`) |
| Bass / Piano / Vocal | ABC staff rows; empty lanes omitted. | ABC / playback data |
| Electronic | Own ABC staff row + `⚡` symbol (hidden when `other` is silent). | Demucs `other` via `harmonic_comb.transcribe_stem(..., instrument="electronic")` |
| Drums | 5-line percussion staff appended below ABC when `studio_drums.json` has events (TCN default, band-flux fallback). Kit map: `kick` step -3 / feet stem down; `snare`, `closed_hat` ×, `open_hat` ⊗, `crash` × / hands stem up. Neutral/percussion clef, time signature, bar lines, measure numbers, rests, flags/beams, ledger lines, click/highlight sync. | `studio_drums.json` |

### Track controls, audition & sync

- **Track controls:** no Solo bar. Fixed left track labels are real
  `<button>`s (focus toggle); the drum label exposes 5 sub-lane buttons
  (`kick/snare/open_hat/closed_hat/crash`) with counts that dim the other lane
  and audition that drum voice. Drums/guitar tracks share the same scrolled
  `#track`, playhead and x-based highlight/audition.
- **Stem mute (client ↔ staff iframe):** embedded client `#scoreTitle` for
  Studio is `🎹 Studio` + 4 mute buttons (Piano/Guitar/Bass/Drums). Client
  posts `velox-staff-mute` to the staff iframe; staff switches from mixed
  `<audio>` to synchronized stem `<audio>` elements (main audio becomes muted
  transport) and reports `velox-staff-mute-state` (`muted`, `stems`). Mute
  resets when loading a mode.
- **Audition:** Guitar/Bass use the plucked-string family (Karplus-Strong,
  long sustain; min ~1.9 s guitar / 2.4 s bass); drums use 5 dedicated synth
  voices. Clicking/playing a guitar note animates a vibrating string.
- **Linear time map:** `reflowAbcTimeLayout()` horizontally remaps each ABC
  measure from its printed bounds to the linear time bounds (`xAtTime` has
  only 2 anchors; `startX..timelineEndX`). Keeps cursor speed constant and ABC
  rows aligned with custom TAB/drum rows. Do not restore per-notehead/onset
  anchors in `buildTimeMap` (that made the cursor accelerate/slow down).

### Guitar lane cleanup & display

- **`studio_engine.clean_guitar_lane()`:** drop `generated-chords` once real
  notes/stems exist; merge same-pitch repeats (`repeat_tol=0.06`); suppress
  octave ghosts (`octave_tol=0.04`) and same-onset clusters (`cluster_tol=0`);
  allow up to 2 notes/onset; cap 7 notes/bar (`min_onset_gap=0.10`, using
  `bar_seconds`). Legacy single-note defaults remain for tests. API applies
  the same production params on read for old sessions.
- **TAB display:** note names (not fret digits) in chips, sustain lines with
  end ticks, chord symbols above the 6 strings; controls show current → next
  harmony chip (`#harmonyInfo`).
- **Chords:** returned as `chords` in `/piano-staff/data` (computed from
  `chord.lab` when old `studio_tracks.json` lacks them).

### Generated-audio pitfall

- `studio_drum_{kick,snare,closed_hat,open_hat,crash}.wav` are generated lane
  stems and must be excluded from `_original_audio_files()` /
  `piano_engine.is_original_audio()`. Before the fix, opening Studio after
  drum rendering picked `studio_drum_crash.wav` as playback audio
  (near-silent → play appeared silent) and could misdirect stem separation.
  Always keep the uploaded song as `audio_url`.

### Regression tests (25 targeted tests pass)

- `tests/test_music_staff_api.py`: guitar reopen/tab payload, cached
  transcription skips model, studio drums + original audio selection, studio
  guitar TAB/staff toggle + layered stem/mute controls.
- `tests/test_harmonic_comb.py`: harmonic comb + electronic instrument
  validation; `test_guitar_bundle_writes_six_string_tab_and_abc` in
  `tests/test_studio_engine.py`.
- `tests/test_frontend.py`: frontend behavior.
