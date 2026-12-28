# Check read access before choosing Fine detail

RePixel checks that it can open the transformer, decoder and configuration before offering a Fine detail version or starting a run. If Full lacks read access and Light is available, automatic selection picks Light. Losing access to the shared decoder makes both versions unavailable.
