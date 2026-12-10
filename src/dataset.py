import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


IMAGE_SIZE = 224
NUM_CLASSES = 21

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RiceDataset(Dataset):

    def __init__(self, root, split, transform=None):

        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.samples = []

        split_path = self.root / split

        if not split_path.is_dir():
            raise FileNotFoundError(split_path)

        for label_id in range(NUM_CLASSES):

            class_path = split_path / str(label_id)

            if not class_path.is_dir():
                raise FileNotFoundError(class_path)

            images = sorted(path for path in class_path.glob("*.jpg") if path.is_file())
            if not images:
                raise ValueError(f"No JPEG images in class directory: {class_path}")
            self.samples.extend((image_path, label_id) for image_path in images)

        self.targets = [
            label for _, label in self.samples
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as img:
            if img.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} image: {image_path}")
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def load_label_mapping(path):

    with open(path, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    if set(mapping.values()) != set(range(NUM_CLASSES)):
        raise ValueError("Invalid label mapping")

    if len(mapping) != NUM_CLASSES:
        raise ValueError("Expected 21 classes")

    return mapping


def get_transforms(
    augmentation=False,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD
):

    train_operations = []

    if augmentation:

        train_operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=10,
                fill=128
            ),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1
            )
        ])

    train_operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_transform = transforms.Compose(
        train_operations
    )

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    return train_transform, eval_transform


def create_dataloaders(
    root,
    batch_size=32,
    num_workers=2,
    augmentation=False,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    pin_memory=False,
    seed=42
):

    import torch

    train_transform, eval_transform = get_transforms(
        augmentation=augmentation,
        mean=mean,
        std=std
    )

    datasets = {
        "train": RiceDataset(
            root, "train", train_transform
        ),
        "validation": RiceDataset(
            root, "validation", eval_transform
        ),
        "test": RiceDataset(
            root, "test", eval_transform
        )
    }

    generator = torch.Generator().manual_seed(seed)

    loaders = {}

    for split, dataset in datasets.items():

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator if split == "train" else None
        )

    return loaders
