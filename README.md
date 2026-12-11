# NeuroDrive

**Learning to steer from a front camera** · CSC 2611 final project · Aditya Miriyala and Koushik Cherukuri

**[Open the executed project notebook](deliverables/NeuroDrive-Final-Notebook.ipynb)** · [Read the model results](docs/results.md) · [Reproduce the experiment](docs/reproduce.md)

Can a model learn to steer through an unfamiliar simulated road by watching an expert drive? We recorded a MetaDrive expert’s camera images and steering commands, trained four models, and tested their predictions on routes held out from training. We then gave the selected model control of the simulated car.

![A recorded road image, the cropped camera input, and its reflection with the steering label reversed](docs/figures/steering-input.png)

*One training decision. Cropping removes the sky from the model input. Reflecting the road reverses the steering label from −0.155 to +0.155.*

## What worked

The **reflected-data CNN** had the lowest validation error and the lowest held-out test error. Training the same CNN with mirrored examples reduced its test route-averaged steering error by **42.6%**, from **0.05566** to **0.03197**. On the three held-out simulator drives it reached **two destinations** and left the road on the third.

| Model | Contributors | Validation MAE | Test MAE |
| --- | --- | ---: | ---: |
| Random Forest | Aditya Miriyala and Koushik Cherukuri | 0.05554 | 0.03335 |
| Plain CNN | Aditya Miriyala and Koushik Cherukuri | 0.07205 | 0.05566 |
| **Reflected-data CNN** | **Koushik Cherukuri** | **0.03750** | **0.03197** |
| CNN-LSTM | Aditya Miriyala | 0.07054 | 0.04340 |

MAE is the mean absolute difference from the expert’s normalized steering command. Each route has equal weight. Lower values indicate closer agreement. The zero-steering and training-mean baselines appear alongside the four trained models below.

![Paired validation and test error bars for the four models and two constant baselines](docs/figures/steering-comparison.png)

## How the experiment worked

```mermaid
flowchart TD
    A["Record expert drives at 10 Hz"] --> B["Validate frames, actions and timestamps"]
    B --> C["Freeze 14 routes into 8 training, 3 validation and 3 test"]
    C --> D["Crop and normalize images, then build five-frame windows"]
    D --> E["Fit four models on common training endpoints"]
    E --> F["Select the checkpoint and model using validation MAE"]
    F --> G["Compare predictions on 2,154 held-out endpoints"]
    F --> H["Drive the three held-out routes in MetaDrive"]
```

The frozen dataset contains **7,229 frames**. The Random Forest and the two CNNs see the current frame. The CNN-LSTM also sees four earlier frames. All four predict the same endpoint action with the current speed and navigation input. The [experiment protocol](docs/model_experiment.md) explains the split, overlap checks and checkpoint selection.

## Read the notebook

| Sections | What to look for |
| --- | --- |
| 1–4 | Setup, data cleaning, preprocessing, training-label exploration and common evaluation rules |
| 5–8 | One section per model, with contributor credits, fitting code, a validation graph and interpretation |
| 9–11 | Head-to-head comparison, prediction errors and the six recorded closed-loop trials |
| 12–13 and appendix | Meridian Quarter city extension, limitations, next experiment and original project source |

The notebook contains **33 executed code cells and 11 saved figures**. Reading the saved outputs requires no simulator or dataset download. To rerun the analysis, follow the [notebook setup guide](docs/reproduce.md).

## Explore the repository

| Location | Contents |
| --- | --- |
| [Final notebook](deliverables/NeuroDrive-Final-Notebook.ipynb) | Complete course submission |
| [Documentation](docs/README.md) | Results, methods, simulator setup and research history |
| [Python package](src/neurodrive/) | Data collection, validation, model fitting and simulator evaluation |
| [Scripts](scripts/) and [configurations](config/) | Experiment entry points and frozen settings |
| [Tests](tests/) | Data integrity, model behavior and simulator checks |
| [Project deliverables](deliverables/README.md) | Final notebook and earlier check-in materials |
| [Research release](https://github.com/aditya9064/AI-tools-final-project/releases/tag/neurodrive-week14-2026-11-30) | Recorded data, trained checkpoints and drive reports |

The benchmark covers one training seed and three test routes in one simulator. The [city extension](docs/city_generalization.md) uses a different task, training corpus and evaluation suite.
