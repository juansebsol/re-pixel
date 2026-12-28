# Keep compatible imports usable during batch processing

General and Art imports use Candle when Burn cannot read the weights. A desktop pipeline test builds a small network with zero weights, checks full, half and mixed precision across tiles, and verifies that changing the file interrupts the image and allows a retry.

Each upscaler now protects its own weights. The engine records the models a job chose when queued. A named installation can run alongside jobs that use other models. Only single-file imports still wait for all enhancements because the file determines the model.
