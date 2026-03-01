

import pandas as pd


def generate_data_dictionary(df):
    data_dict = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Non-Null Count": df.count()
    })
    return data_dict


def check_missing_values(df):
    return df.isnull().sum()


def basic_statistics(df):
    return df.describe()

