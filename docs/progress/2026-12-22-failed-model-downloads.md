# 2026-12-22 — A failed model download says why, and how to install the model by hand

[Issue 27](https://github.com/juansebsol/re-pixel/issues/27): every model download failed with "network: could not reach
the model source", which does not say what is wrong or what to do. The shared downloader drops the cause of a connection
failure, and a model could be installed from a file only for some models.

## The change

- **`repixel-core`**: `DownloadProblem`, with the reason, the site, and each file still missing with its address.
- **`repixel-inference`**: after a connection failure, one request to the same address finds the cause (`reach.rs`).
  `Inference::install_files` installs any model from files chosen by hand, recognised by size and SHA-256 (`chosen.rs`).
- **`repixel-engine`**: `models.install_files`, and `problem` in a failed download job.
- **`repixel-cli`**: `models install-files MODEL FILE...`; a failed download prints the cause, what to do and the files'
  addresses.
- **The window**: a new window, opened only when a download fails for one of these causes: what happened, what to do,
  each missing file with "Open in Browser", then "Choose Files…", and "Try Again". It waits while another window is open.

The cause is asked for by RePixel only until the shared downloader reports it; then `reach.rs` and its dependencies go.

## Checks

- `cargo xtask ci` on an Apple silicon Mac: all six steps passed, 302 tests.
- Each cause is told apart against servers on this computer: a name that is not found, a refused and a cut connection, a
  connection that is not secure, a redirect that leads to a blocked site, a missing file, and a name that leads to this
  computer.
- With the command line and an isolated store: General downloaded as before; with a proxy that was not running, its
  download named the proxy and listed both files; General, Web photo and the compression repair were installed by hand
  from their published files. The compression repair could not be installed from a file before.
- The window was drawn off screen for General, the face model, the dust model and the compression repair, in the dark and
  the light theme.

## Not run

- Windows and Linux; the system's file dialog and the browser opened from the window; Photo, Art, Text, Fine detail,
  the face model and the dust model installed by hand.
- The connection of the people who reported the issue: which of these causes it is, is not known yet.
