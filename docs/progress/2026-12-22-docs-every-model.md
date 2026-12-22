# 2026-12-22 — The docs name every model

The README said RePixel has six upscaling models and did not say which. It has ten models: seven that enlarge, with
Photo's faster version, and three that restore (faces, compression, dust and scratches). Other pages were behind too.

- **`README.md`**: two tables, Enlarge and Restore, with each model's name, maker, download size and licence, as
  `repixel-cli models terms` reports them. The scale is left out: any model's result can be made any size. A note
  says which model Photo runs, what Denoise uses, and which publishers state no terms for their weights.
- **`docs/model-support.md`** and **`docs/model-licensing.md`** said two and three models are offered, and that none is
  for release. They now list the ten, and say that none meets the whole checklist yet. General was still called Fast.
- **`docs/parity-checklist.md`**, **`docs/automation.md`** and **`ROADMAP.md`**: the models added since are named, and
  `models.terms` and `models.download` list every model they take.
- **`models.download`**: its summary in the command list left out Photo, its faster version and Fine detail.
