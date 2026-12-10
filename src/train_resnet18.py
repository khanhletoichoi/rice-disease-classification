"""ResNet18 training and final evaluation. Run from repository root as a module."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from src.dataset import (IMAGENET_MEAN, IMAGENET_STD, create_dataloaders,
                         load_label_mapping)
from src.evaluate import export_evaluation
from src.models.resnet18 import build_resnet18
from src.train import fit, make_class_weights, set_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((ROOT / 'config/training.json').read_text(encoding='utf-8'))
REVISION = 'c8ed15d1572a5bdcd6368cb5aa6e2b0de36a44c3'


def checked_loaders(dataset_root, config, device, workers):
    mapping = load_label_mapping(ROOT / 'config/label_mapping.json')
    if load_label_mapping(Path(dataset_root) / 'label_mapping.json') != mapping:
        raise ValueError('Drive and repository label mappings differ')
    loaders = create_dataloaders(dataset_root, batch_size=config['batch_size'],
                                 num_workers=workers, augmentation=config['augmentation'],
                                 mean=config['mean'], std=config['std'], seed=config['seed'],
                                 pin_memory=device.type == 'cuda')
    for split, expected in DEFAULTS['dataset'].items():
        dataset = loaders[split].dataset
        if len(dataset) != expected or set(dataset.targets) != set(range(21)):
            raise ValueError(f'Unexpected split {split}: {len(dataset)} images; expected {expected}')
    return mapping, loaders


def train_run(dataset_root, run_dir, *, batch_size=32, epochs=15, lr=1e-4,
              patience=4, augmentation=True, class_weights=False, workers=2,
              device='cuda'):
    device = torch.device(device)
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f'Use a new run directory: {run_dir}')
    if batch_size < 1 or epochs < 1 or lr <= 0 or patience < 1 or workers < 0:
        raise ValueError('Invalid training settings')
    config = dict(seed=DEFAULTS['seed'], image_size=224, batch_size=batch_size,
                  mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD), augmentation=augmentation,
                  pretrained=True, pretrained_weights='IMAGENET1K_V1', architecture='resnet18',
                  freezing='none', learning_rate=lr, use_class_weights=class_weights,
                  scheduler=None, dataset_revision=REVISION, resize='aspect_ratio_preserving_pad',
                  padding_color=[128,128,128], resize_interpolation='LANCZOS', num_workers=workers,
                  augmentation_operations=['RandomHorizontalFlip(p=0.5)', 'RandomRotation(10, fill=128)',
                                           'ColorJitter(0.1,0.1,0.1)'] if augmentation else [],
                  gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None)
    set_seed(config['seed'])
    mapping, loaders = checked_loaders(dataset_root, config, device, workers)
    model = build_resnet18(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    weights = make_class_weights(loaders['train'].dataset) if class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights).to(device)
    history, best = fit(model, {s: loaders[s] for s in ('train','validation')},
                        optimizer, criterion, device, model_name='resnet18',
                        output_dir=run_dir/'results', checkpoint_dir=run_dir/'checkpoints',
                        config=config, label_mapping=mapping, epochs=epochs, patience=patience)
    print('Validation:', json.dumps(best, indent=2))
    print('Checkpoint:', run_dir/'checkpoints/best_model.pth')
    return history, best


def evaluate_run(dataset_root, run_dir, *, workers=2, device='cuda', measure_latency=False):
    """Evaluate only the selected run, after comparing validation results."""
    run_dir = Path(run_dir)
    output_dir = run_dir/'results'
    if (output_dir/'test_metrics.json').exists():
        raise FileExistsError('Test evaluation already exists for this run')
    device = torch.device(device)
    checkpoint = torch.load(run_dir/'checkpoints/best_model.pth', map_location='cpu', weights_only=True)
    if checkpoint['model_name'] != 'resnet18' or checkpoint['num_classes'] != 21:
        raise ValueError('Not a 21-class ResNet18 checkpoint')
    config = checkpoint['config']
    set_seed(config['seed'])
    mapping, loaders = checked_loaders(dataset_root, config, device, workers)
    if checkpoint['label_mapping'] != mapping:
        raise ValueError('Checkpoint label mapping differs')
    model = build_resnet18(pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device)
    weights = config.get('class_weights')
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device) if weights is not None else None)
    metrics = export_evaluation(model, loaders['test'], device, mapping, output_dir,
                                criterion=criterion, measure_latency=measure_latency)
    print('Test:', json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train','evaluate'])
    parser.add_argument('--dataset-root', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', choices=['cuda','cpu'])
    parser.add_argument('--workers', default=2, type=int)
    parser.add_argument('--batch-size', default=DEFAULTS['batch_size'], type=int)
    parser.add_argument('--epochs', default=DEFAULTS['epochs'], type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--patience', default=DEFAULTS['early_stopping_patience'], type=int)
    parser.add_argument('--no-augmentation', action='store_true')
    parser.add_argument('--class-weights', action='store_true')
    parser.add_argument('--measure-latency', action='store_true')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; enable a GPU runtime')
    if args.mode == 'train':
        train_run(args.dataset_root, args.run_dir, batch_size=args.batch_size, epochs=args.epochs,
                  lr=args.lr, patience=args.patience, augmentation=not args.no_augmentation,
                  class_weights=args.class_weights, workers=args.workers, device=args.device)
    else:
        evaluate_run(args.dataset_root, args.run_dir, workers=args.workers, device=args.device,
                     measure_latency=args.measure_latency)


if __name__ == '__main__':
    main()
