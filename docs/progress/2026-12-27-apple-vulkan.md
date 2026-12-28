# Apple Vulkan inference

On ARM64 Linux, the opt-in Apple Vulkan path starts the current block before reading the next one. It expands one quantized matrix at a time for half-precision products and uses strided windows for VAE downsampling. It keeps the token batches for Light and the wait after each block.

The reference tests now report elapsed time for each tile alongside the existing image comparisons. The earlier fork measurements in the hardware guide predate this integration.
