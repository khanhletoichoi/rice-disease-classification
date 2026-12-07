# Project Instructions

## Project Overview

University project for Introduction to Machine Learning.

The objective is to classify rice plant conditions using
image classification and develop a practical web application.

The dataset contains 21 classes:

- 1 healthy class
- 9 disease classes
- 8 pest classes
- 3 nutrient deficiency classes

## Project Status

Data collection, cleaning, preprocessing and EDA
have been completed.

Dataset:

- Original images: 37,978
- Processed images: 19,029
- Training images: 13,321
- Validation images: 2,858
- Testing images: 2,850
- Image size: 224 x 224 RGB

Dataset source:
minhhungg/rice-disease-dataset

Verified revision:
c8ed15d1572a5bdcd6368cb5aa6e2b0de36a44c3

Google Colab dataset path:
/content/drive/MyDrive/RiceProject/processed_dataset

Do not repeat data cleaning or change dataset splits.

## Required Models

- Baseline CNN
- MobileNetV2
- ResNet18

Use PyTorch and Torchvision.

MobileNetV4 belongs to a separate lab assignment
and is outside the scope of this project.

## Project References

- README.md
- TASKS.md
- CONTRIBUTING.md
- reports/14-project-proposal.pdf
- reports/14-data-report.pdf
- docs/shared_pipeline.md
- config/training.json
- config/label_mapping.json

Read relevant documents before making changes.

## Team Responsibilities

### Team Leader

Branch: feature/cnn

- Shared data loading pipeline
- Shared training and evaluation pipeline
- Baseline CNN
- Model comparison
- Project integration
- Final quality assurance

### Member 2

Branch: feature/mobilenetv2

- MobileNetV2
- Data augmentation experiments
- Class weight experiments
- Model optimization
- Shared inference interface
- MobileNetV2 report

### Member 3

Branch: feature/resnet18-app

- ResNet18
- Streamlit application
- Prediction integration
- Application testing
- ResNet18 and application reports

## Technical Requirements

- Input shape: [B, 3, 224, 224]
- Output shape: [B, 21]
- Preserve label IDs from label_mapping.json
- Use the same dataset splits for all models
- Random seed: 42
- Loss: CrossEntropyLoss
- Apply augmentation only to training data
- Select checkpoints using validation Macro-F1
- Do not tune hyperparameters using test data
- Record actual hyperparameters and dependencies

## Evaluation Requirements

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Per-class classification report
- Confusion matrix
- Training and validation loss curves
- Training and validation accuracy curves
- Inference time under comparable conditions

Never fabricate experimental results.

## Development Rules

- Inspect existing code before implementing new code.
- Reuse shared modules instead of duplicating logic.
- Preserve compatibility between all three models.
- Keep implementations simple and understandable.
- Do not modify another member's work unnecessarily.
- Do not commit datasets or large model checkpoints.
- Do not expose credentials or access tokens.
- Do not push, merge or delete branches without approval.
- Run relevant tests after making changes.
- Clearly distinguish actual test results from untested code.

## Working Process

1. Inspect the repository and current Git status.
2. Identify completed tasks and remaining tasks.
3. Implement the assigned task.
4. Run available tests.
5. Document results and remaining limitations.
6. Update task progress based on verified results.

## Deadline

Internal submission deadline:
December 10, 2026, 14:00 (GMT+7).

Prioritize required functionality, reproducibility
and correctness over unnecessary complexity.
