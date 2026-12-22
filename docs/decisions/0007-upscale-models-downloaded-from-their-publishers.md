# 0007 The upscale models are downloaded from their publishers, in one click

Date: 2026-11-25. Status: accepted (the repository owner). Changed 2026-12-22 (the repository owner): the panel's Download
button opens a window that shows the model, its files and their terms, and the download starts when it is confirmed
there.

## Context

The General model (`realesr-general-x4v3`) was used for development only (decided 2026-11-24) and the web-photo model
(`4xNomosWebPhoto_RealPLKSR`) likewise; both had to be fetched by hand and installed from a file. People opening
RePixel saw one model, or none, and did not know where to get the others. Decision 0006 already lets RePixel download
a model from its publisher at the person's request.

## Decision

- RePixel offers General and Web photo as downloads from their publishers' own pinned addresses: Real-ESRGAN's GitHub
  release v0.2.5.0 and Philip Hofmann's Hugging Face repository at revision `49d5da19`. Each file is checked against
  its size and SHA-256, kept in the person's models folder and registered with the shared client as its own tool.
  RePixel still hosts, mirrors and bundles nothing.
- One click: neither file's terms ask to be accepted, so the panel's Download button starts the download, and the
  model becomes the one chosen when it is done. Their terms are shown by `models.terms` and `repixel-cli models terms`.
- The development-only status of both models ends with this decision.

## Consequences

- What the terms say, stated plainly: Real-ESRGAN's code is BSD-3-Clause and its weights carry no terms of their
  own; they were trained on DF2K and OST, collections published for research (DIV2K, half of DF2K, for academic
  research). The web-photo weights are CC-BY-4.0 and need credit to Philip Hofmann, which RePixel gives in its name,
  `NOTICE` and `ATTRIBUTION.md`; the image sources of its training set are not reviewed. Whether results may be used
  commercially is the person's call, as with the face model.
- If a stricter reading is wanted later, the General model's file can be marked `accept_required`, which turns its
  one click into the face model's terms window; nothing else changes.
