# Video Sorter

Video Sorter is a terminal-first video organizer with a full-screen TUI, keyboard navigation, and a searchable command palette. It classifies videos into folders you choose by sampling frames with ffmpeg, sending a contact sheet to an OpenAI-compatible vision model, and then moving (or copying) the file. It has no built-in category list or personal folder taxonomy.

Video Sorter is a fork of Image Sorter and reuses its workflow, resume/undo machinery, and confidence gating. The image tool remains in `image_sorter/` for reference; this package is `video_sorter/`.

## Features

- Select multiple source folders one at a time; each is scanned recursively, and overlapping folders are de-duplicated.
- Use existing destination folders as categories. Optional descriptions are stored in `folder_descriptions.json` beside the destination folder.
- Frame sampling scales with duration: 3 frames for short clips, up to 16 for long files, with 3% edge margins to skip fade-in/fade-out black frames.
- Two-pass accuracy strategy: a 3-frame fast pass decides clear matches; everything else gets a full contact sheet. Fast-pass frames are reused byte-for-byte in the full pass, so a full pass costs only the additional seeks.
- Scene-change-aware sampling supplements the uniform plan so punchlines and establishing shots are not missed.
- Uncertain matches go to `needs_review/`; never-invented destination folders; unmatched videos stay in place.
- Exact dedup (byte-identical re-saves are skipped) plus a perceptual fingerprint that routes re-encoded or cropped copies of an already-sorted video to a `possible_duplicate/` review lane instead of silently skipping or filing them.
- Preview a sort, run a pre-batch accuracy spot-check on a random sample, retry failed items, and undo the latest batch.
- Optional burned-in timestamps on contact-sheet tiles; copy-instead-of-move mode; cross-filesystem moves verify by size before deleting the original.
- Optional GPU audio transcription (faster-whisper on CUDA), off by default; fold up to 400 characters of transcript into the prompt as untrusted secondary context.
- NVDEC-accelerated frame decode when ffmpeg reports CUDA hwaccel and an NVIDIA GPU is present; CPU fallback otherwise.

## Requirements

- Python 3.11 or newer
- `ffmpeg` and `ffprobe` on PATH (no auto-install; the app fails fast with instructions if missing)
  - Windows: `winget install Gyan.FFmpeg` - Linux: your package manager - macOS: `brew install ffmpeg`
- An image-capable server with an OpenAI-compatible chat-completions API
- For GPU transcription only: `faster-whisper` with a CUDA build of CTranslate2 (install the `cuda` extra), and `TRANSCRIPTION_ENABLED = True` in `video_sorter/config.py`

## Install and run

This installs the terminal app as one command. You do not need to open or run the individual Python modules.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
video-sorter
```

Linux or macOS:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
video-sorter
```

You can also install directly with `python -m pip install -e .` or launch with `python -m video_sorter` from the project directory.

The full-screen TUI opens to a workflow dashboard. Use **↑/↓** and **Enter** to navigate, or press **/** or **Ctrl+P** to search commands. Press **q** to exit. Sort workflows accept multiple source folders one at a time.

The default endpoint is `http://localhost:1234/v1/chat/completions`. Change it in Settings or set `VIDEO_SORTER_LM_URL`. The app detects a loaded model when the server exposes `/v1/models`; otherwise, enter the model ID in Settings or set `VIDEO_SORTER_MODEL`. If the server requires authentication, set `VIDEO_SORTER_API_KEY`; the key is not displayed or written to run logs.

At startup the app sends one cheap multi-image probe request; if the server answers with valid JSON, frames are sent as separate images for the whole run, otherwise every classify call uses a contact sheet. This is decided once per run, never per file.

For a multi-folder workflow, enter one source path and answer **Yes** when asked whether to add another folder. Paths with spaces can be entered normally. Sort workflows scan recursively; the folder auto-sort workflow uses the selected folder's direct child folders as categories.

## Category folders

Create a destination root and add one subfolder for each category. The folder names are used as the allowed classifier labels. Descriptions are optional; the app prompts for missing ones and helps write them before a run.

```text
destination-root/
  <category-folder>/
  <another-category-folder>/
```

The app does not invent destination folders during classification. An unmatched video stays in its source folder. Review and rename operations ask for confirmation before moving or renaming files; preview a sort before applying it.

Describe categories in concrete, example-grounded terms (for example: "clips of the Drake-pointing format with a tech product as the subject"); this classifies far more accurately than a bare folder name.

## Accuracy over speed

Confidence gating matches the source tool: only unambiguous, high-confidence matches (0.95+) move directly; everything else lands in `needs_review/` for a human decision. The pre-batch spot-check runs 15-25 sampled files (or 10% of the batch, whichever is smaller) through a forced dry run and prints predicted folder, confidence, and reason so prompt or description problems surface before a large live run.

Files longer than the configured max duration (default 3 hours, editable in Settings) are routed to review without any frame extraction.

## Temp hygiene

Frame extraction pipes ffmpeg's stdout straight into memory; nothing is written to disk in the common path. The end-of-run summary prints `temp used: N bytes (cleaned)`. A temp arena is cleaned at three levels (run-loop `finally`, `atexit`, and SIGINT/SIGTERM handlers), and an orphan sweep at startup removes `video_sorter_*` temp directories older than 6 hours left by a hard kill (SIGKILL, power loss). The run log rotates at 10 MB with 3 backups.

## Data and privacy

Video frames (and, when transcription is enabled, audio sent to the local whisper model) are used for classification. Frame images are sent to the configured chat-completions endpoint. With the default endpoint, that is a service on the same machine; if you configure a remote endpoint, frames are sent there.

Rename resume, failure, and undo data are stored in `VIDEO_SORTER_STATE_DIR` when set, or `~/.video-sorter` otherwise. Sorting logs, manifests, and run statistics are stored in the selected destination root. These files can contain full local paths and category labels. Keep them private and do not commit them. The `.gitignore` excludes generated logs, manifests, category descriptions, and Python caches.
