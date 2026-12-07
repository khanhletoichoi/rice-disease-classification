# Contribution Guidelines

## Git Workflow

- Do not push directly to main.
- Work on your assigned feature branch.
- Pull the latest changes before starting work.
- Create a Pull Request when a task is completed.
- Request a review before merging.
- Do not force-push shared branches.

## Commit Convention

Use descriptive commit messages.

Examples:

- feat: implement baseline CNN
- feat: add MobileNetV2 training pipeline
- feat: implement ResNet18 classifier
- feat: add image prediction interface
- fix: correct dataset label mapping
- docs: update experimental results

## Training Rules

- Use the same processed dataset and fixed splits.
- Use the shared label_mapping.json.
- Apply augmentation only to the training set.
- Select model checkpoints using validation Macro-F1.
- Do not tune models using the test set.
- Record hyperparameters and random seed.
- Save training history and evaluation results.
- Store large model checkpoints on Google Drive.

## Daily Updates

Each member reports:

1. Completed tasks
2. Current tasks
3. Problems or blockers
4. Next tasks

## Definition of Done

A task is complete when:

- The implementation runs successfully.
- Results and instructions are provided.
- The code is pushed to GitHub.
- The assigned report section is completed.
- The Pull Request has been reviewed.
