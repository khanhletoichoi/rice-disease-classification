# Shared training pipeline

All models use the existing `src/dataset.py` and the fixed dataset splits
(13,321 Train / 2,858 Validation / 2,850 Test), with the 21-class mapping in
`config/label_mapping.json`. Keep the test set untouched during model selection.
Use `config/training.json` as the starting defaults. The training API takes
explicit parameters, so pass the actual values used for each run. On Colab,
verify that the Drive copy of `label_mapping.json` exactly matches the repository
copy before training.

## Interfaces

Each member implements a constructor in their own `src/models/` module
listed in [TASKS.md](../TASKS.md). Models
accept float tensors of shape `[B, 3, 224, 224]` and return raw logits `[B, 21]`.
Do not apply softmax before CrossEntropyLoss. Record any pretrained weights,
freezing strategy, architecture arguments, transforms, batch size, scheduler
and other settings in `config`. Use the same label mapping in inference.

## Example training (after your own model constructor is available)

```python
from pathlib import Path
import torch
from torch import nn
from src.dataset import create_dataloaders, load_label_mapping
from src.train import set_seed, fit, make_class_weights
from src.evaluate import export_evaluation

# Run from the repository root (e.g. a cloned repo in Colab).
DATASET_ROOT = Path('/content/drive/MyDrive/RiceProject/processed_dataset')
# Each member must choose a Drive output folder they can write to.
CHECKPOINT_ROOT = Path('/content/drive/MyDrive/RiceTrainingOutputs')
MODEL_NAME = 'cnn'  # or mobilenetv2 / resnet18
RUN_NAME = 'baseline'

seed = 42
set_seed(seed)  # before constructing the model and dataloaders
mapping = load_label_mapping('config/label_mapping.json')
assert load_label_mapping(DATASET_ROOT / 'label_mapping.json') == mapping
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)
augmentation = False
batch_size = 32
use_class_weights = False
loaders = create_dataloaders(DATASET_ROOT, batch_size=batch_size,
                            num_workers=2, augmentation=augmentation,
                            mean=mean, std=std, seed=seed,
                            pin_memory=torch.cuda.is_available())
for split, n in {'train': 13321, 'validation': 2858, 'test': 2850}.items():
    assert len(loaders[split].dataset) == n
    assert set(loaders[split].dataset.targets) == set(range(21))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Define/import your own architecture, then instantiate it here.
# model = YourModel(num_classes=21).to(device)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
weights = make_class_weights(loaders['train'].dataset) if use_class_weights else None
criterion = nn.CrossEntropyLoss(weight=weights).to(device)
config = {
    'seed': seed, 'image_size': 224, 'mean': list(mean), 'std': list(std),
    'augmentation': augmentation, 'batch_size': batch_size,
    'pretrained': False,  # set to actual value
    'dataset_revision': 'c8ed15d1572a5bdcd6368cb5aa6e2b0de36a44c3',
    'resize': 'aspect_ratio_preserving_pad', 'padding_color': [128, 128, 128],
}
# Uncomment after model and optimizer are defined:
# history, validation = fit(model, loaders, optimizer, criterion, device,
#     model_name=MODEL_NAME, output_dir=f'results/{MODEL_NAME}/{RUN_NAME}',
#     checkpoint_dir=CHECKPOINT_ROOT / MODEL_NAME / RUN_NAME,
#     config=config, label_mapping=mapping, epochs=15, patience=4)
```

`fit` restores the checkpoint with the best validation Macro-F1. Each experiment
uses a separate `RUN_NAME`; do not overwrite a previous experiment. The actual
model and optimizer must be constructed before calling `fit`. Select all final
configurations on Validation only, then load the selected checkpoint and run:

```python
checkpoint = torch.load(CHECKPOINT_ROOT / MODEL_NAME / RUN_NAME / 'best_model.pth',
                        map_location=device, weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'])
assert checkpoint['label_mapping'] == mapping
metrics = export_evaluation(model, loaders['test'], device, mapping,
                            f'results/{MODEL_NAME}/{RUN_NAME}', criterion=criterion,
                            measure_latency=False)
print(metrics)
```

Use `measure_latency=True` only when comparing on the same device with the same
runtime settings. Latency is batch-1 forward time (ms), excluding image loading,
preprocessing and transfer. Metrics are fractions in [0, 1]. Macro metrics
include all 21 classes. Test metrics are not used to tune model settings.

## Deliverables

Each run writes `config.json`, `history.csv`, `validation_metrics.json`,
`loss_curve.png`, `accuracy_curve.png`, `macro_f1_curve.png`. Final evaluation
adds `test_metrics.json`, `classification_report.csv`, `confusion_matrix.csv`
and `confusion_matrix.png`. The checkpoint on Drive contains model name,
state dict (`model_state_dict`), preprocessing/configuration, label mapping,
best epoch and validation metrics. The run config records the versions of the
shared pipeline dependencies. Use the same compatible PyTorch/Torchvision pair
on Colab for comparable runs. Do not commit `.pth` files or datasets.
Copy any chosen final run's small result files to GitHub. Save checkpoints and
results persistently before the Colab runtime ends. Load only trusted checkpoints.

## Quick test

From the repo root in an environment with the project dependencies installed:

```sh
python -m tests.smoke_test
```

This checks the Baseline CNN's forward and backward passes, then uses temporary
synthetic images and a tiny model for up to three CPU epochs. It covers numeric
label IDs, loader shapes, class weights, checkpoint loading and evaluation export.
Use the [CNN Colab notebook](../notebooks/02_baseline_cnn_colab.ipynb) for the
Drive checks and the actual baseline run.
