# Reference tiles

What the runner's tests compare against. Every input is the tests' own scene (`scene()` in `../main.rs`), drawn with
integer arithmetic only so that another language draws the same pixels.

- `bicubic-x4.f32`: the 16-px scene enlarged to 64 px by PyTorch 2.15.0's
  `torch.nn.functional.interpolate(mode="bicubic", align_corners=False)` on the processor, clamped to 0..1, as
  little-endian f32 `[3, 64, 64]`.
- `x4-c4.png`, `x2-c4.png`, `x1-c4.png`, `x4-c8.png`: 256 × 256 crops at (128, 128) of the 1024-px tiles the
  publisher's own code gives for the scene at 256, 512 and 1024 px (×4, ×2, ×1) at strength 4, and at ×4 at
  strength 8.
  - Code: kandinsky-image-sr at commit `908daa1a26cf942b1ecb06a0b02cab5776e39bb6` (MIT). Its per-tile path
    (`KandinskyImageSRPipeline._infer_tiles`) ran in three processes so each fitted in 16 GB: the pipeline's own
    `_encode`, then the transformer called as `_infer_tiles` calls it, then `corrected = lq - t * prediction`
    through the pipeline's own `_decode` and `tensor_to_pil`.
  - Weights: Kandinsky ImageSR 2.0 at revision `44f95143faaac940723baba66e82ad01e8f0cba7`, checked by SHA-256.
  - Precision: the transformer in BF16 (as the baked model requires), the VAE in f32, on the graphics card (PyTorch's
    MPS) of a MacBook Air M4.
- `klein-dust.png`: the 256 × 256 crop at (128, 128) of the 768-px tile that the dust model's own pipeline gives for the
  scene at 768 px, in 2 steps.
  - Code: Diffusers 0.43.0's `Flux2KleinPipeline` (Apache-2.0) with PyTorch 2.16.0, given the runner's starting noise and
    the full-precision encoding of the instruction in `src/klein/remove-dust.q8`.
  - Weights: the published 4-bit transformer (`unsloth/FLUX.2-klein-4B-GGUF`, revision
    `a09d5bb51ac4000ccd9643d10e9db3ed14200508`), unpacked to f32, and the VAE of `black-forest-labs/FLUX.2-klein-4B`,
    revision `e7b7dc27f91deacad38e78976d1f2b499d76a294`; both checked by SHA-256.
  - Precision: f32, on the graphics card (PyTorch's MPS) of an Apple M5 Pro.
