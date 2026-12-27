# Linux model checks

The installer and runner check the selected GPU and its buffer limits. Dedicated cards also need VRAM. The check before the first tile builds on [#10](https://github.com/juansebsol/re-pixel/pull/10) at `8bc3926`. Integrated graphics use system RAM. The Light version keeps the higher RAM requirement when the GPU shares memory.

The installer shows the amount of reported RAM the check uses. Linux time estimates come from local runs.
