# Project Instructions

This Introduction to Machine Learning project classifies rice plant conditions
into 21 classes using Baseline CNN, MobileNetV2, and ResNet18 in PyTorch and
Torchvision. MobileNetV4 is a separate lab assignment.

## Read Before Changing Code

- [README.md](README.md) for setup and the dataset source.
- [TASKS.md](TASKS.md) for ownership and handoffs.
- [CONTRIBUTING.md](CONTRIBUTING.md) for Git and review rules.
- [Shared pipeline](docs/shared_pipeline.md), [training defaults](config/training.json),
  and [label mapping](config/label_mapping.json) for the model and evaluation contract.
- [Proposal](reports/14-project-proposal.pdf) and [data report](reports/14-data-report.pdf)
  for project context. Use the processed splits documented in the data report.

## Implementation Rules

- Inspect Git status and existing code before starting. Reuse the shared modules
  and preserve compatibility with all three models.
- Use the fixed Drive dataset and the same label IDs and splits for every model.
  Keep data cleaning and EDA outside model-development work.
- Accept float tensors of shape `[B, 3, 224, 224]` and return raw logits
  `[B, 21]`. Use seed `42`, CrossEntropyLoss, Train-only augmentation, and
  Validation Macro-F1 for checkpoint selection.
- Keep Test for final evaluation. Record actual settings and dependencies and
  report only metrics from experiments that ran. Use the evaluation outputs and
  latency protocol in the shared pipeline guide.
- Run relevant tests and record what was verified and what remains untested.
- Keep changes in the assigned scope. Obtain authorization before pushing,
  merging or deleting branches. Keep datasets, checkpoints and credentials
  out of Git.
