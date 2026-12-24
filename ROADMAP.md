# Roadmap

Each phase delivers working functionality with tests and documentation. Nothing is listed as done until it runs.

| Phase | Scope | State |
|---|---|---|
| 0 | Ecosystem audit, dependency selection, compatibility proof, documentation | ✅ done (2026-11-24) |
| 1 | Workspace, crate boundaries, framework window, engine and command registry, CLI, gate | 🟡 done except settings, menu bar, keymap, fonts pin, i18n catalog, CI workflows |
| 2 | Image workspace: import (JPEG, PNG) through craft codecs, queue, viewport (zoom, pan, fit, actual size), comparison modes, source-preserving export | ✅ done (2026-11-24) |
| 3 | Local AI inference: an `image.upscale` runner on the shared engine contract, first Real-ESRGAN model, CPU and Metal, install through the shared client, progress, cancellation and errors | 🟡 done for development (2026-11-24); open: the weights licence decision, upstreaming the runner ([docs/model-integration.md](docs/model-integration.md)), speed |
| 4 | Tiled inference (✅ seamless tiles), memory budgets, previews, custom sizes, batch, export settings | 🟡 tiling done |
| 5 | More models one at a time (Real-ESRGAN variants, SwinIR, HAT, SPAN), denoise, deblur, JPEG artifact removal, face restoration | 🟡 seven enlarging models, denoise, JPEG artifact removal and face restoration done; open: deblur ([docs/model-support.md](docs/model-support.md)) |
| 6 | CLI parity, MCP with filesystem roots, agent permissions, gateway compatibility | ⬜ |
| 7 | Release: cross-platform builds and installers ([Windows and Linux plan](docs/design/windows-linux.md), before video), benchmarks, accessibility and security review, audits | ⬜ |
| 8 | Generative restoration, more backends, HDR, RAW, very large images, launcher | 🟡 Fine detail, dust and scratch removal and colorizing done |
| 9 | Video ([plan](docs/design/video.md)): the Images \| Video switch, opening, viewing and trimming videos, a video list, with upscaling marked as coming soon; then video models, writing videos with their sound, runs that pick up where they left off | ⬜ |

Out of scope for the first release: frame interpolation, layers and general editing, text-to-image, cloud-only
processing, accounts and subscriptions.
