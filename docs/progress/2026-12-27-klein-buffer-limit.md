# Klein buffer limits on Linux

The installer and runner now check the decoder’s 288 MiB FP16 or 576 MiB FP32 buffer. Klein widens 512 tokens at a time on Linux, so that operation takes 36 MiB. The previous check counted all 5,120 tokens together and rejected working buffer sizes below 360 MiB.
