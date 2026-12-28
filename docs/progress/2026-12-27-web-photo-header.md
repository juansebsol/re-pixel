# Keep Web Photo tile planning consistent with model loading

The planner and runner now follow the same sequence of RealPLKSR blocks and use the same output convolution. Unused weights no longer change the tile limit. Header parsing accepts the same 100,000,000-byte maximum as safetensors 0.6. On Linux with a known buffer limit, an unreadable installed header stops planning.

RePixel remembers the most recent Web Photo tile limit. Reinstalling or changing the file path, length or modification time invalidates it. The runner still checks each tile against its loaded network.

On an M1 running Linux, a synthetic 160-channel model enlarged a 512 × 512 image to 2048 × 2048 in four OpenGL tiles or one Vulkan tile. OpenGL kept the same tile limit with an unused 8192-channel tensor and with headers at 16 MiB or one byte either side. Across import and processing, the four-tile run opened the installed weights 4 times, down from 17.
