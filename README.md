# Rice Disease Classification

## Project Overview

An image classification system for identifying rice plant
conditions, including diseases, pests, nutrient deficiencies,
and healthy plants.

Course: Introduction to Machine Learning

## Dataset

Source:
https://huggingface.co/datasets/minhhungg/rice-disease-dataset

Verified revision:
c8ed15d1572a5bdcd6368cb5aa6e2b0de36a44c3

- Original images: 37,978
- Processed images: 19,029
- Number of classes: 21
- Input size: 224 x 224 RGB

| Split      | Images |
| ---------- | -----: |
| Train      | 13,321 |
| Validation |  2,858 |
| Test       |  2,850 |

## Models

- Baseline CNN
- MobileNetV2
- ResNet18

## Technologies

- Python
- PyTorch
- Torchvision
- Google Colab
- Streamlit
- Scikit-learn

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Access

The processed dataset is stored in a shared Google Drive folder.

Configure the local dataset path before training.

## Evaluation

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix
- Inference Time

## Team Workflow

See TASKS.md and CONTRIBUTING.md.

## Project Status

- [x] Data collection
- [x] Data cleaning
- [x] Exploratory data analysis
- [x] Data preprocessing
- [ ] Model training
- [ ] Model evaluation
- [ ] Application development
- [ ] Final report
