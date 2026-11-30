NEURODRIVE VISUAL PRESENTATION

Open the single file NeuroDrive-Presentation.html in a desktop browser.
It embeds every image, both MP4 recordings, model data, and JSON evidence.
No internet connection, installation, or model training is required.

Controls
Right: next animation step, then next slide
Left: rewind one animation step
Shift + Left / Right: skip directly between slides
F: fullscreen
N: speaker notes
O: contents
Home / End: first / last slide
Use the on-slide controls to inspect model inputs and recorded predictions.

This source folder is an alternate lightweight version. Open index.html with
the assets and evidence folders beside it. Optional Python preview: python3 serve.py

Evidence boundaries
CNN layer geometry is schematic. Activation maps and LSTM states come from saved
weights. Inference players replay recorded/computed outputs. Driving videos are
actual native simulator recordings. Position paths reconstruct logged telemetry.
The city model remains unqualified; all failed outcomes remain visible.

The original benchmark, checkpoints, reports and prior ZIPs were preserved.
