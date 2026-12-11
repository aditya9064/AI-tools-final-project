# Steering model results

[Executed notebook](../deliverables/NeuroDrive-Final-Notebook.ipynb) · [Fixed protocol](model_experiment.md) · [Repository overview](../README.md)

The reflected-data CNN produced the lowest validation route-macro MAE (**0.03750**) and the lowest test route-macro MAE (**0.03197**). Route-macro MAE first averages absolute steering errors within each route, then gives each route equal weight. All figures below come from the saved notebook outputs.

## Random Forest

**Aditya Miriyala and Koushik Cherukuri.** A 160-tree forest uses an 8 × 16 grid of color averages, adjacent-cell brightness differences, speed and navigation. Its validation route-macro MAE was **0.05554**. Average error ranged from about **0.010 on CC-020** to **0.097 on CC-014**. The forest handled two routes with the same curve-block pattern quite differently.

![Random Forest mean absolute error on each validation route, with a dashed line at the route average](figures/forest-routes.png)

## Plain CNN

**Aditya Miriyala and Koushik Cherukuri.** Three convolutional layers encode the current frame. A dense head combines the image representation with speed and navigation to predict one steering command.

![CNN architecture showing the 64 image features and four auxiliary inputs feeding the steering head](figures/cnn-architecture.png)

The first epoch had the lowest validation error (**0.07205**). By epoch 8, training mean squared error had fallen while validation route-macro MAE had risen to **0.08904**. The experiment used the epoch 1 checkpoint.

![Plain CNN validation error by training epoch with the selected first checkpoint highlighted](figures/cnn-learning-curve.png)

## Reflected-data CNN

**Koushik Cherukuri.** During training, a horizontal flip reverses the image columns and steering sign and swaps the left and right navigation indicators. This gives the same CNN examples of bends in the opposite direction. The training data contained **1,337 negative-turn frames and 208 positive-turn frames**.

The selected checkpoint came from epoch 18. Its validation error still varied by steering direction. Positive turns averaged **0.122** absolute error across 97 examples, compared with **0.027** across 577 negative turns.

![Reflected-data CNN validation steering error grouped by negative turns, near-straight commands and positive turns](figures/reflected-cnn-turns.png)

## CNN-LSTM

**Aditya Miriyala.** The CNN encoder processes five ordered frames spanning 0.4 seconds. An LSTM summarizes their 64-value image features into a 48-value output. The steering head uses this output together with current speed and navigation.

Epoch 6 achieved **0.07054** validation route-macro MAE. On C-011, average error was **0.08394** across 453 decisions. Near step 59 the model predicted roughly +0.14 as the expert drove straight. Around step 159 it produced roughly −0.02 while the expert held about −0.06.

![Expert and CNN-LSTM steering traces across all eligible observations on validation route C-011](figures/lstm-route.png)

## Why reflection helped

The plain and reflected-data CNNs shared their architecture, seed, optimizer and prediction endpoints. Reflection exposed the model to the same road geometry with the steering direction reversed. The test turn MAE fell from **0.05316 to 0.03969**, and the straight-segment MAE fell from **0.05773 to 0.02525**. The resulting **42.6% reduction** in test route-macro MAE is the measured benefit on this split and seed.

| Method | Validation route MAE | Test route MAE | Test turn MAE | Test straight MAE |
| --- | ---: | ---: | ---: | ---: |
| Always straight | 0.04816 | 0.04041 | 0.08470 | 0.00114 |
| Training mean | 0.05080 | 0.04110 | 0.07229 | 0.01323 |
| Random Forest | 0.05554 | 0.03335 | 0.04567 | 0.02331 |
| Plain CNN | 0.07205 | 0.05566 | 0.05316 | 0.05773 |
| **Reflected-data CNN** | **0.03750** | **0.03197** | **0.03969** | **0.02525** |
| CNN-LSTM | 0.07054 | 0.04340 | 0.04030 | 0.04742 |

The constant-zero baseline was especially accurate on straight segments. The Random Forest was the closest trained competitor on the primary test metric. The small number of independent routes limits how widely the ranking can be generalized.

## What happened when the model drove?

A recorded-image evaluation keeps the expert’s camera trajectory fixed. In a closed-loop trial, a steering error changes the next camera frame. The selected CNN and zero-steering controller each drove the same three empty routes once with a shared speed controller targeting 20 km/h.

| Route | Reflected-data CNN | Zero steering |
| --- | --- | --- |
| SCC · seed 16 | Arrived, 99.1% progress | Off road, 24.4% |
| CSC · seed 17 | Off road, 16.0% | Off road, 17.8% |
| SC · seed 18 | Arrived, 98.6% | Off road, 45.4% |

![Final simulator camera views from the three held-out drives under learned steering](figures/terminal-camera-views.png)

The simulator can trigger arrival before its progress counter reaches 100%. These six trials cover three straight-and-curve layouts in fixed conditions. Section 12 of the [notebook](../deliverables/NeuroDrive-Final-Notebook.ipynb) reports the separate city experiment with intersections and traffic.
