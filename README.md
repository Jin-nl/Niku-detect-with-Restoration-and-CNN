# Niku Detect with Restoration and CNN

This project classifies grilled meat doneness from noisy images by using a two-stage pipeline:

1. A U-Net restoration model cleans noisy input images.
2. A CNN classifier predicts one of three classes: `undercooked`, `well_cooked`, or `overcooked`.

The repository also includes evaluation scripts, saved result artifacts, and notebooks used during development.

## Project Overview

The workflow is split into three parts:

- `models/restoration_model.py`: trains the image restoration model on paired noisy/clean images.
- `models/cnn_classifier.py`: trains the classifier on labeled doneness images.
- `cnn_tester.py`: restores and classifies all test images, then exports predictions.
- `niku_analyzer.py`: computes class-wise precision, recall, F1-score, and a confusion matrix from tester outputs.

## Dataset Layout

This project expects the following local dataset structure:

```text
dataset/
  niku_edr/
    niku_in/     # noisy restoration inputs
    niku_out/    # clean restoration targets
  niku_exre/
    overcooked/
    undercooked/
    well_cooked/
  niku_tsfn/
    overcooked/
    undercooked/
    well_cooked/
```

Current local dataset counts:

- `dataset/niku_edr`: 15,000 noisy images and 15,000 clean target images
- `dataset/niku_exre`: 1,500 classifier training images, 500 per class
- `dataset/niku_tsfn`: 1,800 noisy test images, 600 per class

## Environment Setup

Use Python 3.10+ and install the required packages:

```bash
pip install -r requirements.txt
```

Main dependencies:

- `torch`, `torchvision`
- `Pillow`
- `numpy`
- `matplotlib`
- `scikit-learn`

## Training

Train the restoration model:

```bash
python models/restoration_model.py
```

Train the CNN classifier:

```bash
python models/cnn_classifier.py --architecture resnet18
```

Useful optional arguments:

- `--epochs`
- `--batch-size`
- `--lr`
- `--image-size`
- `--num-workers`
- `--no-pretrained` for classifier training

Model checkpoints are written to:

- `models/restoration_model.pth`
- `models/cnn_classifier.pth`

## Inference and Evaluation

Run the full restoration + classification pipeline:

```bash
python cnn_tester.py
```

This generates:

- `results/predictions.csv`
- `results/cnn_tester_control.niku`
- `results/cnn_tester_results.niku`

Analyze the predictions:

```bash
python niku_analyzer.py
```

This generates:

- `results/metrics.txt`
- `results/confusion_matrix.png`

## Current Result Snapshot

From the saved `results/metrics.txt` in this project:

| Class | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| overcooked | 0.9019 | 0.8583 | 0.8796 |
| undercooked | 0.9696 | 0.9583 | 0.9640 |
| well_cooked | 0.8333 | 0.8833 | 0.8576 |

Average F1-score: `0.9004`

## Repository Structure

```text
.
|-- cnn_tester.py
|-- niku_analyzer.py
|-- models/
|   |-- cnn_classifier.py
|   |-- restoration_model.py
|   `-- *.pth
|-- notebooks/
|   |-- cnn_classifier.ipynb
|   `-- restoration_model.ipynb
|-- results/
|   |-- confusion_matrix.png
|   |-- metrics.txt
|   `-- other generated outputs
`-- dataset/
```

## Notes

- The code automatically uses CUDA when available, otherwise it falls back to CPU.
- `cnn_tester.py` enables horizontal-flip test-time augmentation by default. Use `--disable-tta` to turn it off.
- Large local assets such as datasets and trained checkpoints are intentionally excluded from Git tracking in this repository configuration.
