# Run the final notebook

[Final notebook](../deliverables/NeuroDrive-Final-Notebook.ipynb) · [Experiment protocol](model_experiment.md) · [Model results](results.md)

## Read or export the saved run

Open the notebook on GitHub to read the saved code, tables and figures. For an HTML copy, download the notebook, open it in Jupyter, and use its HTML export command while the saved outputs are present.

## Refit the four models

1. Download the [research ZIP](https://github.com/aditya9064/AI-tools-final-project/releases/download/neurodrive-week14-2026-11-30/NeuroDrive-Research-v1.zip) and extract it. The resulting `NeuroDrive/` folder contains the raw frames, frozen manifest, model scores and recorded drives.
2. Download the [final notebook](../deliverables/NeuroDrive-Final-Notebook.ipynb) from this repository and place it inside the extracted `NeuroDrive/` folder.
3. Use Python 3.10–3.12. From the extracted folder, create a virtual environment, install the analysis dependencies and start JupyterLab. The following commands use a POSIX shell.

```sh
python3.10 -m venv .venv-notebook
source .venv-notebook/bin/activate
python -m pip install numpy pillow torch scikit-learn matplotlib jupyterlab ipykernel
python -m jupyterlab NeuroDrive-Final-Notebook.ipynb
```

4. Select the environment’s Python kernel and run all cells in order. Allow several minutes on CPU and roughly 2 GB of free memory. For comparison with the original Python 3.10.19 environment, see the [exact package versions](../requirements-ml-lock.txt).

The notebook rebuilds the data manifest and checks it against the archive, refits all four benchmark models, selects on validation, and reports the largest difference from the saved score table. Temporary files hold the new checkpoints. The driving sections read recorded trials, including failures.

## Run the simulator or restore a full checkout

Use the [MetaDrive setup guide](metadrive_setup.md) for the tested simulator environment and the [release restoration guide](github-artifacts.md) for the larger city datasets, checkpoints and reports. The [model protocol](model_experiment.md) includes the command-line training entry point.
