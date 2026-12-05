# SepsisGuard
Personalized Disease Risk Prediction Using Temporal Deep Learning for Early Sepsis Prediction







## Project Overview
SepsisGuard is a retrospective research prototype designed to predict the risk of Sepsis-3 onset in adult ICU patients using temporal clinical data from MIMIC-IV v3.1.

The project uses six hours of historical clinical observations to predict the risk of sepsis within the following six hours.

## Research Objectives
- Develop a temporal deep learning model for early sepsis risk prediction.
- Analyze trends in vital signs and organ-function indicators.
- Evaluate model performance using patient-level training, validation, and testing splits.
- Develop a clinician-oriented demonstration application.

## Dataset
- Source: MIMIC-IV v3.1
- Population: Adult ICU patients
- Prediction observation window: 6 hours
- Prediction horizon: Next 6 hours
- Total prediction windows: 408,375
- Positive windows: 4,596
- Negative windows: 403,779
- Hourly records: 2,450,250

All prediction windows passed the initial structural integrity check.

## Clinical Features
The candidate features include:
- Heart rate and blood pressure
- Respiratory rate and oxygen saturation
- Body temperature
- Urine output and creatinine
- Bilirubin and platelet count
- Glasgow Coma Scale
- Arterial PaO2/FiO2 ratio
- Vasopressor activity
- Patient age and gender

Missing clinical measurements are retained as missing values with corresponding missingness indicators.

## Model Development
The planned workflow includes:
1. Data preprocessing
2. Missing-value handling
3. Feature normalization
4. Temporal sequence preparation
5. Deep learning model training
6. Model evaluation and comparison
7. SepsisGuard demonstration application

Model architecture and performance results will be documented after implementation and evaluation.

## Data Splitting
Patient-level dataset splitting:
- Training: 70% hash-based allocation
- Validation: 15%
- Testing: 15%

Patients are assigned to exactly one split to prevent patient overlap between datasets.

## Technology Stack
- Google BigQuery
- Python
- Google Colab
- TensorFlow or PyTorch
- GitHub
- Streamlit (planned demonstration interface)

## Important Research Limitations
- The current sepsis-label implementation uses an assumed baseline SOFA score of zero. This limitation will be documented and assessed.
- The dataset is retrospective and de-identified.
- This prototype is intended for research and clinical decision-support demonstration, not autonomous diagnosis or treatment.
- Clinical label validation and model performance evaluation are still in progress.

## Project Status
**Current stage:** Temporal dataset construction completed; initial structural validation passed. Deep learning preparation and training are next.

## Data Privacy
MIMIC-IV patient-level data, credentials, and private access information are not included in this repository.

## License
To be determined.
