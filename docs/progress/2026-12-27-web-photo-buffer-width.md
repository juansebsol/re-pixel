# Size Web Photo tiles for imported weights

Web Photo reads convolution widths from the installed safetensors header when Linux reports a GPU buffer limit. The memory estimate uses the same widths. The runner checks the loaded network before it sends a tile to the GPU.

On the M1, a synthetic model with a 160-channel mixer enlarged a 512 × 512 input to 2048 × 2048 after reopening the model store. OpenGL used four tiles under its 128 MiB limit. Apple Vulkan used one tile under its 512 MiB limit.

The Linux tile test now checks mandatory GPU and Apple Vulkan settings before it can skip an unavailable adapter. It failed as expected with software rendering forced and with required Vulkan hidden.
