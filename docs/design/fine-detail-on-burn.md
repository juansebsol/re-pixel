# Fine detail on Burn (experiment)

Status: built on the branch `fine-detail-burn`, 2026-12-07, for the owner to compare with today's Candle version
before the Windows and Linux port ([windows-linux.md](windows-linux.md)).

**Decided the same day: Macs keep Candle; Windows and Linux run the transformer on Burn.** The code picks the engine
by system. The app still refuses Fine detail off the Mac until it has run on real PCs.

## Why

Fine detail has two parts:
- **The VAE** (the image encoder and decoder) already runs on Burn.
- **The transformer** (the 4-billion-number part) runs on Candle.

Candle can reach a graphics card in only two ways:
- **Metal**, on Macs;
- **CUDA**, on NVIDIA cards, which needs NVIDIA's own libraries on the computer.

Burn reaches graphics cards through wgpu, using the system's standard interfaces: Metal on a Mac, Vulkan on Linux,
Vulkan or DirectX 12 on Windows. Nothing from a card maker has to be shipped or downloaded. So a transformer on Burn
could run on NVIDIA, AMD and Intel cards alike.

## What was built

`crates/upscale-diffusion/src/transformer_burn.rs` is the same network on Burn. It follows the Candle version
(`transformer.rs`) step by step, and rounds to BF16 where that version does, on a card that computes in BF16 (a
Mac's). Burn's shaders on Windows and Linux (WGSL) have no BF16, so there those steps stay in f32 (since 2026-12-09):

- **8-bit weights.** The blocks' linear layers are Burn's block-scaled 8-bit tensors (signed values, one f16 scale
  per 32), made from the very Q8_0 bytes Candle uses. There's no new file: the same 4.2 GB file, or the
  publisher's file quantized the same way as it is read. They are multiplied in f32 and rounded to BF16, as Candle
  does.
- **In f32:** layer norms, the RMS norms of queries and keys, the interleaved rotary positions, residuals and
  modulation.
- **Attention:** Burn's plain attention (scores, softmax, product), in BF16. Since 2026-12-09 it takes one head at a
  time, which holds a twentieth of the scores.
- **Patches:** cut and put back on the processor, which is exact.

**The switch.** `TransformerEngine` in the code: Candle on a Mac, Burn elsewhere. The app and `repixel-cli` read
`REPIXEL_FINE_DETAIL_ENGINE`, and `burn` or `candle` there picks the engine, to compare the two.

**Tests** (in `tests/it/main.rs`):
- `burn_and_candle_draw_the_same_tile` runs a small model of the same shape on both engines. It covers three
  forms: the publisher's file read into 8 bits, kept in BF16, and RePixel's 8-bit file.
  - The engines come out about 33 dB closer than a step to the neighbouring strength.
  - Two planted mistakes reached only 14–17 dB: a rotation turned the wrong way, and a norm over the wrong axis. The
    test asks for more than 25 dB.
- `the_real_model_matches_the_publishers_pipeline` now runs both engines against the publisher's own results.

## Measured (Apple M4, fanless, 16 GB)

**Picture.** Distance from the publisher's own pipeline on its reference crops (higher is closer; the floor is
42 dB):

| Scale, strength | Candle | Burn |
|---|---|---|
| 4×, 4 | 50.3 dB | 49.9 dB |
| 2×, 4 | 46.4 dB | 48.0 dB |
| 1×, 4 | 48.5 dB | 48.5 dB |
| 4×, 8 | 47.6 dB | 46.6 dB |

On a photo (the owl, 256 → 1024 px at strength 4), the two engines' tiles are 40.1 dB apart. That is about as far
apart as the publisher's own two precision settings (41–46 dB), and not visible.

**Speed and memory.** One 1024-px tile (the owl at 4×, strength 4), each engine in its own run of a release build,
in two passes:
- the first right after a 10-minute check, with Candle first;
- the second after waiting for the chip to cool, with Burn first.

The Mac had about 3.4–3.8 GB in swap from other open apps both times, so both engines ran slower than the 37–44 s
per tile measured on this Mac on 2026-12-06.

| | Load | First tile of a session | Each further tile | Peak memory |
|---|---|---|---|---|
| Candle, pass 1 | 5.2 s | 147 s | 59–72 s | 8.1 GB |
| Burn, pass 1 | 6.6 s | 280 s | 79–83 s | 8.0 GB |
| Candle, pass 2 | 4.4 s | 72 s | 40–44 s | 8.3 GB |
| Burn, pass 2 | 8.3 s | 210 s | 45–51 s | 8.1 GB |

- **Each further tile:** Burn is about 10% slower in the fair pass (47 s against 42.5 s on average), about 25% in
  the busier one. In pass 2 Candle ran warmer than Burn ("fair" for 16 of 21 heat readings, against 10 of 37 for
  Burn) and was still faster.
- **The first tile of a session** takes about 2¼ minutes longer on Burn. Burn measures its kernels for the
  transformer's matrix sizes and its attention (autotune), and the results are not kept between sessions. In the app
  that is once per session: the model stays loaded, and Fine detail's tiles are always 1024 px.
- **Memory:** the same, about 8 GB, since both hold the same 8-bit weights.

## What it means

- **On a Mac, nobody would see a difference in the picture.** The Burn version matches the publisher's results as
  closely as Candle does.
- **On a Mac, Candle is a little faster:** about 10% per tile, and about 2¼ minutes less for the first tile of a
  session. Keeping Candle on Macs costs nothing, since both engines read the same file.
- **On Windows and Linux, Burn is the route that needs nothing from NVIDIA** and works on AMD and Intel cards too.
  On an RTX 3070 (8 GB), with the transformer taking turns with the VAE on the card, a tile takes about 45 s and
  the card holds at most 5.2 GB after the first tile. Without BF16 there, the tiles are 40.7–43.8 dB from the
  publisher's results, against 46–50 dB on the Mac ([2026-12-09-fine-detail-8gb-card-stage-2.md](../progress/2026-12-09-fine-detail-8gb-card-stage-2.md)).
- **Possible later gains:**
  - attention and the 8-bit products in f16 rather than BF16 and f32: done on Linux since 2026-12-12, with the VAE's
    convolutions as matrix products. On an RTX 3090 a tile takes 7.5 s instead of 56 s, and comes out closer to the
    publisher's results (48.0 dB against 43.8 dB at 4×) ([hardware-support.md](../hardware-support.md#the-linux-speed-up-2026-12-12),
    [progress](../progress/2026-12-12-fine-detail-faster-on-linux.md)). Not tried on Windows, whose WGSL route would
    probably gain the same.
  - Burn's SPIR-V route (`vulkan`) on Linux: tensor cores for f16 products, a tile in 5.2 s, but the Photo model
    30–50% slower; not taken while every model shares the route.
  - keeping the kernel measurements between sessions: Burn's `persistence` feature, off for the reason given in
    [hardware-support.md](../hardware-support.md).

## Not done

- Not run on Linux, or on AMD or Intel cards. On Windows it has run in tests on an RTX 3070 only
  ([2026-12-09-fine-detail-8gb-card-stage-3-round-1.md](../progress/2026-12-09-fine-detail-8gb-card-stage-3-round-1.md)).
- Offered on Windows since 2026-12-09 on PCs with a graphics card with 8 GB of its own and 16 GB of memory
  ([2026-12-09-fine-detail-on-pcs.md](../progress/2026-12-09-fine-detail-on-pcs.md)); still refused on Linux.
- Burn's kernel measurements (autotune) are not kept between runs, so each session's first tile pays for them again.
