import pandas as pd


def clean_category(value):
    if pd.isna(value):
        return value
    if isinstance(value, str):
        return value.replace('.', '').replace(' ', '').replace('_', '').lower()
    return str(value).lower()
