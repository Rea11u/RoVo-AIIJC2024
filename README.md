# RoVo AIIJC2024

RoVo AIIJC2024 is an audio-classification research project prepared for AIIJC 2024. The repository contains training and testing datasets, experiment notebooks, utility scripts, model weights, and prediction results for voice/audio recognition experiments.

## Contents

- `Idex/` - early notebook experiments and dataset copies.
- `NeuroX/` - main project workspace with datasets, utilities, trained weights, and submission/result CSV files.
- `models/` - saved Keras model artifact.
- `train.zip` and `test.zip` - source dataset archives.
- `Проект Neurox.pdf` - project presentation document.

## Stack

Python, TensorFlow/Keras, Librosa, NumPy, Pandas, scikit-learn, SciPy, Matplotlib, Mutagen, SoundFile, noisereduce.

## Project Notes

The project experiments with audio preprocessing, feature extraction, model training, and prediction export. The dataset includes `.mp3` audio samples, CSV labels, trained `.h5` weights, and a `.keras` model file.

Large binary assets are tracked with Git LFS.

## Basic Setup

```bash
pip install -r requirements.txt
```

For notebook experiments, open:

```text
Idex/IdexProject.ipynb
```

Utility scripts are located in:

```text
NeuroX/Utilites/
```

## Repository Name

GitHub repository names cannot contain spaces, so the repository is published as `RoVo-AIIJC2024`; the project title remains `RoVo AIIJC2024`.
