# Fine detail on shared Linux GPUs

The Burn runner checks packed weights before use and reads one block per upload on shared Linux GPUs. Full and Light use the same loader. Light keeps its joined projections, variable block widths and bridge. The runner preserves the smaller work batches and device reset errors from #56.

The Linux VAE uses matrix products for stride-one convolutions, adapted from [#11](https://github.com/juansebsol/re-pixel/pull/11) at `7197ad1`. The Apple Vulkan path requires `REPIXEL_APPLE_VULKAN=1`. It limits staging buffers and releases idle GPU memory during sustained system memory stalls.
