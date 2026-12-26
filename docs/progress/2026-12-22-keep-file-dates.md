# 2026-12-22 — Exports can keep the original file's dates

Community request 7 ([GitHub issue #19](https://github.com/juansebsol/re-pixel/issues/19)), first part. An export got
the date it was written, so a folder of enhanced photos lost its order by date.

## Changed

- **Export window:** a check box, "Keep the original file's dates" ("modified date" on Linux), off by default and
  remembered. It is in Preferences too, because results saved automatically never open the window.
- **CLI and automation:** `repixel-cli upscale --keep-file-date`, and `keep_file_date` in the `spec` of `export.run`,
  `export.run_selection` and every `save`. A `spec` without it works as before.
- **What is kept:** the modified date, and the created date on Windows and macOS. Linux lets no program set a created
  date. Standard library only: no new dependency, no `unsafe`.
- **When a date cannot be kept** (the original was moved, or the disk refuses), the export still succeeds and says so
  in its warnings.
- **The window now shows an export's warnings**, which only the CLI did: "Note: …" at the settings column's foot and
  in the status bar, and "Saved, with a note" in the image list. This includes the older warning that a JPEG cannot
  keep transparency.

## How

- `crates/image-io/src/dates.rs` sets the dates on the finished file, not on the temporary one it is written as. On a
  disk without hard links (exFAT memory cards and drives) the shared writer ends with a copy, which would lose them.
- Each date is set on its own, so a disk that takes only one keeps that one. The modified date goes first, because
  setting it on macOS moves a later created date back to it.
- On Windows the file is opened only for changing its dates, so a virus scanner that holds a new file open for a
  moment does not get in the way.

## Tests

- An export with the option has the original's modified and created dates; one without it does not; the original's
  own dates do not change.
- An export whose original is gone is written, with a warning.
- In the window: the check box is reached with Tab and set with Space, the choice is remembered, the file has the
  date, and the panel shows the note when the original is gone.
