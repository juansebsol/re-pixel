# Reuse weights across token batches

On Apple Vulkan, Fine detail and Klein expand compressed weights once for the batches that use them. The temporary matrices stay local to the projection or feed-forward step. Each batch still waits for the GPU so the desktop gets a chance to draw.

On a 16 GB M1 running Linux, a synthetic 2,560 × 10,240 Q8 feed-forward matrix took a median 220.8 ms for four batches of 1,024 tokens with repeated conversion and 216.8 ms with reuse. Five interleaved runs per path after warm-up gave identical sampled output rows.

The combined synthetic Full, Light and Klein integration tests took a median 32.66 s before and 32.95 s after over four runs each. Peak process memory stayed near 1.63 GiB. The 99th percentile Wayland frame interval was 16.7 ms in both runs. These tests use small models and cannot establish a speedup or peak memory use with the published weights.
