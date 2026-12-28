# Retry tile planning after a settings change

A save to the shared AI settings could stop an image even when another connection changed. RePixel now discards the tile plan, checks the original model and weights, and plans once more before starting inference. A different model or another save during the retry still stops the job.
