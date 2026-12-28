# Refresh General’s denoise weights and size Photo tiles from the model

General blends the main and weak-denoise networks in 32-bit precision. The desktop checks both files between tiles and reloads the model when either changes.

Photo checks the output channels, the padded query, key and value projections, and the largest attention branch before choosing a tile. A synthetic DAT network with 128 output channels ran a 16 × 16 input on an M1. OpenGL allowed tiles up to 128 × 128 and Vulkan allowed 256 × 256. Both rejected a tile one pixel wider and taller than their limit.
