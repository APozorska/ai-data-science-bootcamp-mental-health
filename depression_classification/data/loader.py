import pandas as pd
from pathlib import Path


COLUMN_MAPPING = {
    "Name": "name",
    "Gender": "gender",
    "Age": "age",
    "City": "city",
    "Working Professional or Student": "occupation_status",
    "Profession": "profession",
    "Academic Pressure": "academic_pressure",
    "Work Pressure": "work_pressure",
    "CGPA": "cgpa",
    "Study Satisfaction": "study_satisfaction",
    "Job Satisfaction": "job_satisfaction",
    "Sleep Duration": "sleep_duration",
    "Dietary Habits": "dietary_habits",
    "Degree": "degree",
    "Have you ever had suicidal thoughts ?": "suicidal_thoughts",
    "Work/Study Hours": "work_study_hours",
    "Financial Stress": "financial_stress",
    "Family History of Mental Illness": "family_history_mental_illness",
    "Depression": "depression",
}


def load_csv(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """
    Load a CSV file and normalize known source column names.
    Args:
        path (str | Path): The path to the CSV file.
        columns: Optional column names to select and order in the result.
    Returns:
        pd.DataFrame: A pandas DataFrame containing the data from the CSV file.
    """
    data = pd.read_csv(path).rename(columns=COLUMN_MAPPING)
    if columns is not None:
        data = data.loc[:, columns]
    return data
