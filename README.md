# Machine Learning Models for Depression Risk Classification

## Table of Contents

- [Project Description](#project-description)
- [Pipeline Overview](#pipeline-overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Running the Full Pipeline](#running-the-full-pipeline)
  - [Training and Tuning](#training-and-tuning)
  - [Evaluation](#evaluation)
  - [Prediction](#prediction)
- [Examples](#examples)
- [Contributing](#contributing)
- [Contact](#contact)

---

## Project Description

This repository implements a reproducible machine learning pipeline for depression risk classification using anonymized survey data. 
The workflow covers data preprocessing, feature engineering, model training, hyperparameter tuning, evaluation, and prediction on external datasets.

**Key Features:**
- Modular, config-driven pipeline
- Custom transformers for advanced preprocessing and feature engineering
- Automated model selection and evaluation
- Clear logging and reporting
- Designed for reproducibility and easy experimentation

**Technologies:** 
- Python (`pandas`, `numpy`, `matplotlib`, `scikit-learn`)
- Jupyter Notebook


**Dataset**

Source: [Kaggle competition - Exploring Mental Health Data](https://www.kaggle.com/competitions/playground-series-s4e11)

**Features**
- Name (`name`) : Identifier for participants (anonymized)
- Gender (`gender`): Participant's gender identity
- Age (`age`): Participant's age
- City (`city`): Location of residence
- Working Professional or Student (`occupation_status`): Current occupation category
- Profession (`profession`): Specific profession/field of work
- Degree (`degree`): Educational qualification
- CGPA (`cgpa`): Academic performance measure
- Academic Pressure (`academic_pressure`): Level of pressure from academic responsibilities
- Work Pressure (`work_pressure`): Level of pressure from work responsibilities
- Study Satisfaction (`study_satisfaction`): Level of satisfaction with studies
- Job Satisfaction (`job_satisfaction`): Level of satisfaction with current job
- Work/Study Hours (`work_study_hours`): Daily hours spent on work/study
- Sleep Duration (`sleep_duration`): Average daily sleep hours
- Dietary Habits (`dietary_habits`): Eating patterns and food preferences
- Have you ever had suicidal thoughts? (`suicidal_thoughts`): History of suicidal ideation (Yes/No)
- Financial Stress (`financial_stress`): Level of stress related to financial situation
- Family History of Mental Illness (`family_history_mental_illness`): Presence of mental illness in family (Yes/No)
  
**Target Variable** 
- Depression (`depression`): Binary indicator (1 = Yes, 0 = No) of depression risk

**Methodology**
- Load data
- Data preparation & exploration
- Preprocessing
- Feature selection
- Training and hyperparameter tuning
- Evaluation
- Model selection & prediction

**Trained Models:**
- Logistic Regression
- Random Forest

*Future work may include: Multi-Layer Perceptron (MLP), XGBoost*

---



## Pipeline Overview

![Pipeline Overview](docs/pipeline.PNG)

---

## Project Structure
```
ai-data-science-bootcamp-mental-health/
├── config/                         # Main configuration file
├── data/
│   ├── external/                   # External datasets for prediction
│   └── raw/                        # Raw data file
├── depression_classification/
│   ├── data/                       # Data loading utilities
│   ├── models/                     # Model definitions, evaluation, and parameter grids
│   ├── pipeline/                   # Pipeline builder
│   ├── preprocessing/              # Custom transformers and preprocessing scripts
│   │   └── custom_transformers/    # Custom feature engineering components
│   ├── utils/                      # Config, logging, and helper functions
│   └── workflows/                  # Training, evaluation, prediction, and orchestration
├── models/                         # Saved models and metadata
├── notebooks/                      # Notebook
├── results/                        # Evaluation metrics and predictions
├── main.py                         # Entry point for the full pipeline
├── train_and_tune.py               # Entry point for training and tuning
├── evaluate.py                     # Entry point for test-set evaluation
├── predict.py                      # Entry point for external-data prediction
└── README.md
```
---

## Installation

Python 3.10 or later and `pip` are required.

**Clone the repository:**

```bash
git clone https://github.com/APozorska/ai-data-science-bootcamp-mental-health.git
cd ai-data-science-bootcamp-mental-health
```

**Create and activate a virtual environment:**

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

**Install the pipeline dependencies:**

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To run the notebooks, install their additional dependencies:

```bash
python -m pip install -r requirements-notebooks.txt
```

To run the test suite, install the test dependencies and run pytest:

```bash
python -m pip install -r requirements-test.txt
python -m pytest
```

GitHub Actions also runs the test suite on pushes and pull requests.

By default, the scripts load [`config/config.yaml`](config/config.yaml), so you can run them without creating a `.env` file.
This is the quick profile. To run the broader search grids and five-fold cross-validation, set `CFG_PATH=config/full.yaml` in `.env`.

To use a different configuration file:

1. Copy [`.env.example`](.env.example) to a new file named `.env` in the repository root.
   On Windows PowerShell, run:
   ```powershell
   Copy-Item .env.example .env
   ```
   On macOS/Linux, run:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and set `CFG_PATH` to the path of your config file, relative to the repository root. For example:
   ```dotenv
   CFG_PATH=config/experiments.yaml
   ```
3. Run the scripts from the repository root. They will load the config file specified by `CFG_PATH`.

---

## Configuration

Pipeline parameters are managed by typed configuration loaded from YAML. The default quick profile is [`config/config.yaml`](config/config.yaml); [`config/full.yaml`](config/full.yaml) provides a broader, more time-consuming search. Both include:
- Data paths and columns
- Feature engineering and selection settings
- Model hyperparameters and search grids
- Cross-validation setup
- Output paths for models, metrics, and predictions

**Example snippet:**  

```yaml
data:
  raw_data_path: 'data/raw/full_data.csv'
  data_splitted_train_path: 'data/train.csv'
  data_splitted_test_path: 'data/test.csv'
models:
  output_dir: 'models'
  to_test:
    - 'logistic_regression'
    - 'random_forest'
...
```


> **Note:**  
> The default config path is `config/config.yaml`. Set `CFG_PATH` in the project-root `.env` file to use a different config file.
>
> To run a new experiment or modify pipeline settings, update the selected YAML profile. Set `CFG_PATH` in `.env` to select a profile other than the quick default.

---

## Usage

### Running the Full Pipeline

To run all steps (training, evaluation, prediction) in sequence:
```
python main.py
```

### Training and Tuning

Train models and perform hyperparameter tuning: 
```
python train_and_tune.py
```

### Evaluation

Evaluate the best model on the test set: 
``` 
python evaluate.py
```

### Prediction

Predict on external data: 
```
python predict.py
```


> **Note:** By default, scripts use the config path from `depression_classification/utils/settings.py` (`CFG_PATH`).  


---

## Examples

**Loading evaluation metrics in a Jupyter Notebook:**

```python
import pandas as pd
metrics = pd.read_json('results/final_evaluation.json')
print(metrics)
```
**Loading predictions:**

```python
preds = pd.read_csv('results/external_data_predictions.csv')
print(preds.head())
```

---
## Contributing

Contributions, suggestions, and issues are welcome!  
Please open an issue or submit a pull request.

---

## License

[MIT License](LICENSE)

---

## Contact

For questions or collaboration, contact:  

**Aleksandra Pozorska**  

- [Email](mailto:a.pozorska9@gmail.com)
- [LinkedIn profile](https://www.linkedin.com/in/aleksandra-pozorska/)  
- [Kaggle profile](https://www.kaggle.com/aleksandrapozorska)
- [SPOJ profile](https://pl.spoj.com/users/a_pozorska94/)


---
