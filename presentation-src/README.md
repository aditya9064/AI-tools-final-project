# NeuroDrive visual presentation

Slide 6 contains the spatial CNN animation. Arrow controls follow its seven stages;
the play button runs the complete forward-pass illustration. The diagram shows
representative feature maps and neurons, with actual recorded activations and sampled
weights from the original steering checkpoints. Kernel tiles show one input channel
of one learned filter. No training occurs in the browser.

To rebuild from the project root, run these commands in order:

```sh
.venv-ml/bin/python scripts/build_visual_presentation.py
.venv-ml/bin/python scripts/export_cnn_diagram.py
cp presentation-src/index.html presentation-src/deck.css presentation-src/deck.js deliverables/NeuroDrive-Visual-Presentation/
.venv-ml/bin/python scripts/package_visual_presentation.py
cp deliverables/NeuroDrive-Presentation.html deliverables/NeuroDrive-Visual-Presentation/NeuroDrive.html
```

The single HTML file embeds its media and evidence. `serve.py` in the output folder
provides an optional localhost preview. The source versions remain separate from
the protected original study and city-training results.
