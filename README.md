# Rice Disease Classification

An Introduction to Machine Learning project that classifies rice images into
21 conditions: 1 healthy, 9 diseases, 8 pests, and 3 nutrient deficiencies.
The project scope includes Baseline CNN, MobileNetV2, and ResNet18 with
PyTorch and Torchvision, and a Streamlit inference application.

## Setup

From the repository root, create a local environment. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tests.smoke_test
```

On macOS or Linux:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m tests.smoke_test
```

For GPU training, use Colab and verify that its PyTorch/Torchvision pair
works with CUDA. Install project dependencies with
`python -m pip install -r requirements.txt` from the cloned repository.
The smoke test uses synthetic images and runs on CPU.

## Dataset

Source revision for [minhhungg/rice-disease-dataset](https://huggingface.co/datasets/minhhungg/rice-disease-dataset):
`c8ed15d1572a5bdcd6368cb5aa6e2b0de36a44c3`. The original dataset has 37,978 images.
The processed dataset contains 19,029 RGB JPEGs of size 224 × 224.

| Split | Images |
| --- | ---: |
| Train | 13,321 |
| Validation | 2,858 |
| Test | 2,850 |

In Colab, mount the shared Drive and use
`/content/drive/MyDrive/RiceProject/processed_dataset`. See the
[shared pipeline guide](docs/shared_pipeline.md) for the label mapping check,
training example and evaluation outputs.

## Streamlit

To run or deploy the Streamlit app with the selected MobileNetV2 checkpoint,
see [the app guide](app/README.md).

## Team Workflow

See [TASKS.md](TASKS.md) for assignments and deliverables and
[CONTRIBUTING.md](CONTRIBUTING.md) for branch and review rules.
