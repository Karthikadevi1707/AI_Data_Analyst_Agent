import os

import pandas as pd


ALLOWED_EXTENSIONS = {"csv", "xlsx"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def read_dataset(filepath):
    extension = os.path.splitext(filepath)[1].lower()

    if extension == ".csv":
        try:
            return pd.read_csv(filepath, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(filepath, encoding="latin-1")

    if extension == ".xlsx":
        return pd.read_excel(filepath)

    raise ValueError("Unsupported dataset format.")
