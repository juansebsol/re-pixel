# Check transformer blocks before loading

The loader checks that every declared block has an output projection before reserving space for the block list. Both Burn and Candle reject inconsistent counts before opening the GPU.
