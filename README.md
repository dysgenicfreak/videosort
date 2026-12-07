# Image Sorter

Image Sorter is a terminal-first image organizer with a full-screen TUI, keyboard navigation, and a searchable command palette. It classifies images into folders you choose, previews or applies moves, retries unmatched images, and suggests clearer filenames. It has no built-in category list or personal folder taxonomy.

## Features

- Select multiple source folders one at a time; each is scanned recursively, and overlapping folders are de-duplicated.
- Use existing destination folders as categories. Optional descriptions are stored in `folder_descriptions.json` beside the destination folder.
- Use readable filenames as secondary classification context. Filenames never override the image itself.
- Preview a sort, route uncertain matches for review, leave unmatched images in place, and undo the latest batch.
- Review rename suggestions before applying them; collisions receive a numbered suffix.
- Process common formats: JPEG, PNG, GIF, WebP, BMP, TIFF, and ICO.
- Sample first, middle, and last frames from animated or multi-page images.

## Requirements

- Python 3.11 or newer
- An image-capable server with an OpenAI-compatible chat-completions API

## Install and run

This installs the terminal app as one command. You do not need to open or run the individual Python modules.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
image-sorter
```

Linux or macOS:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
image-sorter
```

You can also install directly with `python -m pip install -e .` or launch with `python -m image_sorter` from the project directory.

The full-screen TUI opens to a workflow dashboard. Use **↑/↓** and **Enter** to navigate, or press **/** or **Ctrl+P** to search commands. Press **q** to exit. Sort and rename workflows accept multiple source folders one at a time.

The default endpoint is `http://localhost:1234/v1/chat/completions`. Change it in Settings or set `IMAGE_SORTER_LM_URL`. The app detects a loaded model when the server exposes `/v1/models`; otherwise, enter the model ID in Settings or set `IMAGE_SORTER_MODEL`. If the server requires authentication, set `IMAGE_SORTER_API_KEY`; the key is not displayed or written to run logs.

For a multi-folder workflow, enter one source path and answer **Yes** when asked whether to add another folder. Paths with spaces can be entered normally. Sort workflows scan recursively; the folder auto-sort workflow uses the selected folder's direct child folders as categories.

## Category folders

Create a destination root and add one subfolder for each category. The folder names are used as the allowed classifier labels. Descriptions are optional; the app can help write them before a run.

```text
destination-root/
  <category-folder>/
  <another-category-folder>/
```

The app does not invent destination folders during classification. An unmatched image stays in its source folder. Review and rename operations ask for confirmation before moving or renaming files; preview a sort before applying it.

## Data and privacy

Image bytes are sent to the configured chat-completions endpoint for classification or filename suggestions. With the default endpoint, that is a service on the same machine; if you configure a remote endpoint, images are sent there.

Rename resume, failure, and undo data are stored in `IMAGE_SORTER_STATE_DIR` when set, or `~/.image-sorter` otherwise. Sorting logs, manifests, and run statistics are stored in the selected destination root. These files can contain full local paths and category labels. Keep them private and do not commit them. The `.gitignore` excludes generated logs, manifests, category descriptions, and Python caches.
