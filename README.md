# Pharmaceutical Vial Classification

ITU BDS MLOps'26 group project

## About the project

The goal of this project is to classify images of pharmaceutical vials as clean or defective.

- `0` = clean vial
- `1` = defective vial (for example, a vial containing glass, rubber, plastic or sand)

We started with the two notebooks provided in the course and split the code into smaller Python files. We also set up an automated pipeline that downloads the data, trains the model, tests it, deploys it and checks for drift.

## Project structure

We use the Cookiecutter Data Science (CCDS) project structure to keep the different parts of the project organized.

```text
itu-sdse-project/
├── .github/workflows/
│   ├── tests.yml             # Runs the tests
│   ├── train.yml             # Training, validation and deployment
│   └── drift.yml             # Drift checks and retraining
├── .dvc/                     # DVC configuration and metadata cache
├── dagger/
│   └── pipeline.go           # Automated training pipeline
├── data/                     # Training and test data
├── docker/
│   └── Dockerfile.model-serve # Builds the serving image
├── docs/                     # Diagrams and dataset documentation
├── infra/                    # Azure and original DigitalOcean configuration
├── notebooks/                # Original notebooks and requirements
├── src/ccds/
│   ├── config.py             # Configuration
│   ├── dataset.py            # Downloads the data
│   ├── modeling/
│   │   ├── model.py          # CNN model
│   │   ├── train.py          # Trains and evaluates the model
│   │   └── export.py         # Saves the model for validation and serving
│   │   └── promotion.py      # Compares models before deployment
│   ├── monitoring/
│   │   └── drift.py          # Detects drift
│   └── serving/
│       ├── wrapper.py        # Makes and logs predictions
│       └── app.py            # API endpoints
├── tests/                    # Python tests
└── README.md
```

## Data and model

We use DVC to keep track of the dataset metadata. The images are downloaded from the provided object store and are not stored in Git.

We use a convolutional neural network (CNN) built with PyTorch. The model takes 64 x 64 RGB images as input. The data used in training is split into 70% training, 15% validation and 15% test data, while keeping the class distribution similar across the splits.

The training set is used to train the model. The validation set is used to find the classification threshold and calculate the baseline for drift detection. The test set is used to evaluate the trained model. We use MLflow to log training parameters and results, including accuracy and F1-score.

## How to run the project

### Requirements

- Python 3.13
- Go (see `dagger/go.mod` for the version)
- Docker (make sure Docker is running)
- Git

Clone the repository:

```bash
git clone https://github.com/Martin-zxn/itu-sdse-project.git
cd itu-sdse-project
```

### Run the Dagger pipeline

The easiest way to train the model and generate the model artifacts is to run the Dagger pipeline:

```bash
cd dagger
go run .
cd ..
```

Dagger installs the dependencies, restores the metadata, downloads the images, trains and evaluates the model, and saves the files needed for validation and deployment.

### Run the Python files directly (without Dagger)

If you want to run the individual steps locally instead, install the dependencies:

```bash
python -m pip install -r notebooks/requirements.txt
```

Restore the metadata and download the images:

```bash
dvc checkout
PYTHONPATH=src python -c "from ccds.dataset import pull_data_from_dvc; pull_data_from_dvc()"
```

Train the model:

```bash
PYTHONPATH=src python -m ccds.modeling.train
```

Export the model:

```bash
PYTHONPATH=src python -m ccds.modeling.export
```

For PowerShell on Windows, set `$env:PYTHONPATH = "src"` first and remove `PYTHONPATH=src` from the Python commands.

### Model artifacts

The Dagger pipeline exports the following files:

| File | Purpose |
| --- | --- |
| `artifacts/vial_cnn_model.pth` | Trained PyTorch model checkpoint |
| `artifacts/model.pkl` | Model used by the GitHub model-validator action |
| `artifacts/version.json` | Model version and when it was trained |
| `artifacts/drift_baseline_stats.json` | Baseline used to check for drift |
| `models/model/` | MLflow model used for serving |

Training also creates `artifacts/model_results.json` with the evaluation results and `mlflow-state/` with the MLflow logs. These are available when running the Python training script directly, but are not exported by the Dagger pipeline at the moment.

Generated models, artifacts and MLflow logs are kept out of Git. The `model.pkl` file is uploaded to GitHub Actions as an artifact named `model`.

## Testing

We have tests for the dataset, model, drift detection and serving code.

To run the tests locally, install the Python dependencies as shown above, then run:

```bash
python -m pip install pytest
PYTHONPATH=src python -m pytest -v
```

The tests also run through GitHub Actions. We use the provided model-validator action to check whether the trained model makes the correct predictions on known test images.

## Model serving

We use MLflow to serve the trained model and FastAPI to provide the API endpoints. Docker packages the model, code and dependencies together so the model can run locally and in Azure.

### Run the model locally

After generating the model artifacts, build and run the Docker image from the repository root:

```bash
docker build -t model-serve:local -f docker/Dockerfile.model-serve .
docker run --rm --name model-serve -p 5001:5001 model-serve:local
```

You can also run the API without Docker after installing the dependencies and generating the artifacts:

```bash
PYTHONPATH=src python -m uvicorn ccds.serving.app:app --port 5001
```

### API endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | GET | Checks if the model is ready |
| `/invocations` | POST | Sends images to the model and returns predictions |
| `/infer` | POST | Another endpoint for sending images to the model |
| `/version` | GET | Shows the model version and training time |
| `/drift` | GET | Shows whether drift has been detected |

For example, check the local model in a second terminal:

```bash
curl http://localhost:5001/health
```

When the model is ready, it returns `{"status": "ok"}`.

To send a test image to the running model, run this Python example from the repository root:

```python
import base64
from pathlib import Path
import pandas as pd
import requests

metadata = pd.read_csv("data/test/metadata.csv")
image_path = Path("data/test") / metadata.iloc[0]["filename"]
image = base64.b64encode(image_path.read_bytes()).decode()

response = requests.post(
    "http://localhost:5001/invocations",
    json={"instances": [image]},
    timeout=60,
)
response.raise_for_status()
print(response.json())
```

The model accepts images encoded as base64 strings in the `instances` list. It returns predictions, confidence scores and raw outputs.

### Deployed model

We use Azure Container Apps instead of DigitalOcean to host the model. The Azure configuration is in `infra/azure/app.yaml`.

The deployed model is available at:

https://mlops-itu-jtk.victoriousmushroom-818dcf2d.norwayeast.azurecontainerapps.io

The same endpoints work with this URL instead of `http://localhost:5001`.

## GitHub Actions and automation

We use three workflows:

- **Tests (`tests.yml`):** runs the Python tests to check the code.
- **Train and Validate Model (`train.yml`):** runs Dagger, uploads the model artifact, runs the model-validator action, and builds and tests the Docker image. On successful runs on `main`, the image is pushed to GitHub Container Registry (GHCR) and deployed to Azure. Pull request runs do not publish or deploy the image.
- **Check Model Drift (`drift.yml`):** checks the deployed model for drift every day at 06:30 UTC. If drift is detected, it starts the training workflow automatically.

## Monitoring and retraining

The model wrapper logs predictions and confidence scores when it receives images. The drift detection code compares these with the baseline from training to check if the confidence scores or class distribution have changed.

If drift is detected, GitHub Actions starts a new training run. The new model is validated before it can be deployed to Azure. If validation fails, the deployed model is not replaced.

The pipeline currently retrains using the existing dataset, not new labelled images from production. The inference logs are stored in the container and reset when a new model is deployed. After the model passes validation, we compare its F1-score with the currently deployed model's F1-score. The new model is only deployed if its score is higher. If the deployed model does not have a recorded F1-score yet, the validated model is allowed to be deployed.

The deployed model is also monitored through the course's event engine.
