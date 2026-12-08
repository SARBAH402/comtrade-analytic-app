import gzip
import os

import duckdb
import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

REPO_ID = "LESSONED/comtrade-models"
REPO_TYPE = "model"


def get_hf_token() -> str:
    """Retrieve the Hugging Face read token from Streamlit secrets or environment variables."""
    token = None
    try:
        token = st.secrets.get("HF_TOKEN")
    except Exception:
        token = None

    if not token:
        token = os.getenv("HF_TOKEN")

    if not token:
        st.error(
            "Missing `HF_TOKEN`. Add it to `.streamlit/secrets.toml` locally, "
            "Streamlit Community Cloud Secrets, or pass `-e HF_TOKEN=...` in Docker."
        )
        st.stop()
    return token


def _download_hf_file(filename: str) -> str:
    token = get_hf_token()
    return hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type=REPO_TYPE,
        token=token,
    )


@st.cache_data(ttl=3600, show_spinner="Loading trade snapshot from Hugging Face...")
def load_dashboard_data() -> pd.DataFrame:
    """Download the dashboard Parquet snapshot and load it via in-memory DuckDB."""
    local_path = _download_hf_file("comtrade_dashboard.parquet")
    df = duckdb.read_parquet(local_path).df()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["trade_year"] = df["trade_year"].astype(int)
    return df


@st.cache_data(ttl=3600, show_spinner="Loading ML evaluation datasets...")
def load_ml_parquet(filename: str) -> pd.DataFrame:
    """Load one of the pre-computed ML Parquet files (reg, ts, or clust)."""
    local_path = _download_hf_file(filename)
    df = pd.read_parquet(local_path)
    if "trade_date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


@st.cache_resource(show_spinner="Loading trained ML model...")
def load_ml_artifact(filename: str) -> dict:
    """Load a gzipped joblib model bundle from the private Hugging Face repo."""
    local_path = _download_hf_file(filename)
    with gzip.open(local_path, "rb") as gz:
        return joblib.load(gz)