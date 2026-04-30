# Intoxicated Speech Detection

**Authors:** Yanhong Xu; Erick Villanueva Villasenor  
**Project Type:** University coursework / research project  
**Source:** Mirrored from the university's enterprise repository

This repository contains PyTorch pipelines for binary and multi-classification of intoxicated vs. sober speech based on precomputed acoustic features.

The project was originally developed in a university setting, and this repository is mirrored from the university's enterprise repository. It should be understood as an experimental coursework or research-style project rather than a fully cleaned and packaged software release.

## Overview

The main workflow in this repository is:

1. Collect intoxicated and sober audio files from the original corpus.
2. Extract acoustic features with `openSMILE` and save them as JSON.
3. Split the extracted feature file into training, validation, and test sets.
4. Train a simple MLP classifier on the saved feature vectors.

Some scripts still contain absolute paths from the original experiment environment, so local path adjustment is usually required before rerunning the pipeline.

## Quick Start

The most direct training entry point is:

```bash
python modular/argparse_mode.py \
  --train_json /path/to/train.json \
  --test_json /path/to/valid.json
```

You can also override the main hyperparameters:

```bash
python modular/argparse_mode.py \
  --num_epochs 50 \
  --batch_size 64 \
  --hidden_units 128 \
  --learning_rate 0.001 \
  --train_json /path/to/train.json \
  --test_json /path/to/valid.json
```

After training, model weights are saved to `models/`, and TensorBoard logs are written to `runs/`.



## Repository Structure

```text
Intoxicated-Speech-Detection/
├── modular/           # training pipeline, model definitions, evaluation helpers
├── data_pre/          # data extraction, feature generation, dataset splitting
├── exploratory_scripts/ # supplementary notebooks and standalone analysis scripts
├── _research/         # notes, samples, scratch worke and exploration files
├── plots/             # saved figures and visual outputs
├── presentation/      # project slides
├── report/            # project report PDF
└── README.md
```

### `modular/`
This is the core directory of the repository.

- `argparse_mode.py`: command-line training entry point.
- `data_setup.py`: loads feature JSON files and builds the `Dataset` and `DataLoader`.
- `model_builder.py`: defines model architectures, mainly a simple feed-forward network.
- `engine.py`: training and validation loops.
- `train_binary_classifier.py`: alternative training script.
- `evaluation.py`: evaluation-related helper functions.
- `utils.py`: utility functions such as saving models and computing accuracy.
- `experiment.py`: additional experiment-stage evaluation and visualization code.

### `data_pre/`
Scripts for preparing data before training.

- `extract_files.py`: extracts intoxicated and sober audio files from the original corpus structure into separate folders.
- `functions_features_extraction.py`: uses `openSMILE` to extract acoustic features and save them as JSON.
- `split_data.py`: splits the full feature file into `train / val / test`.
- `walk_through_directories.py`: utility script for checking directory contents and label distributions in JSON files.

### `exploratory_scripts/`
Supplementary notebooks and scripts for side analyses, prototypes, and data inspection outside the core training pipeline.

- `exploratory_scripts/annotation_and_transcription_extraction.ipynb`: notebook for inspecting annotation JSON files, prompts, and transcription-related metadata.
- `exploratory_scripts/confusion_matrix_tensorboard.ipynb`: standalone prototype notebook for testing TensorBoard logging and confusion-matrix visualization. It is not part of the intoxicated-speech training workflow.


## Expected Data Format

The training code reads feature JSON files with a structure roughly like this:

```json
{
  "sample.wav": {
    "condiction": "intoxicated",
    "features": {
      "feature_group_1": [0.1, 0.2],
      "feature_group_2": [0.3, 0.4]
    }
  }
}
```

Two details are important:

- The label field is currently spelled `condiction`, and the code expects that exact key.
- All values inside `features` are flattened into a single feature vector before being passed to the MLP.

## Notes

- The repository is still fairly experimental, and several scripts were written for one-off use.
- Some scripts in `data_pre/` and `_research/` contain hard-coded paths and need to be adjusted before reuse.
- The files under `exploratory_scripts/` should be interpreted as supplementary analysis materials, not as canonical pipeline components.
- If the repository is reorganized further, `modular/` and `data_pre/` could be grouped under a higher-level folder such as `scripts/`, but code imports, README commands, and some hard-coded paths would need to be updated accordingly.
