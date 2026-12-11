# NeuroDrive documentation

[Final notebook](../deliverables/NeuroDrive-Final-Notebook.ipynb) · [Repository overview](../README.md)

## Steering experiment

| Question | Guide |
| --- | --- |
| Which model won and where did it struggle? | [Model results and closed-loop outcomes](results.md) |
| How do I run the submitted notebook? | [Notebook reproduction](reproduce.md) |
| Where do the images and steering labels come from? | [Dataset collection and validation](dataset.md) |
| How were routes split and models selected? | [Frozen comparison protocol](model_experiment.md) |
| Which components collect, transform and evaluate data? | [Software architecture](architecture.md) |
| How do I capture new simulated drives? | [MetaDrive setup](metadrive_setup.md) |
| How do I restore the complete artifact snapshot? | [Release restoration](github-artifacts.md) |

## City extension

The Meridian Quarter experiments add intersections, traffic and a desired-speed output. Start with the [city scenario](city_scenario.md), then read the [known-route learning study](city_learning.md) and [generalization experiments](city_generalization.md).

## Project history

The [experiment log](experiment_log.md) and [November status log](PROJECT_STATUS.md) record earlier decisions and measurements. The [original proposal](neurodrive_proposal.pdf) and [legacy CARLA setup](legacy-carla.md) document the project’s starting point.
