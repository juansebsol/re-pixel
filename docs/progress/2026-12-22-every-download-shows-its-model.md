# 2026-12-22 — Every model's download shows first what the model is

Only Fine detail, the dust model and the face model opened a window before their download. General, Photo, Web photo,
Art, Text and the compression repair started at once, without saying which model was fetched, from whom or on what terms.

## The change

- **The window**: every Download button opens the same window: what the model does, its name, maker, size and precision,
  what is fetched and from where, its details, and its files with their licences. The download starts when it is
  confirmed. Decision 0007's one click is changed accordingly.
- **The facts** (`facts.rs`) now cover every model, and a model without them does not compile. The parameters were
  counted from the published weights; the training data is what each publisher's page says.
- **Denoise weights**: with General installed, the window names only the denoise file, as its button does.
- `models.terms` and `repixel-cli models terms` give `facts` for every model. `models.download` is unchanged.

## Checks

- `cargo xtask ci` on an Apple silicon Mac: all six steps passed, 303 tests.
- The window was drawn off screen for General, Photo, Web photo, Art, Text and the compression repair, in the dark or the
  light theme; Fine detail's is as it was.

## Not run

- Windows and Linux.
