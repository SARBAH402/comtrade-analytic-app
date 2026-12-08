# UN Comtrade Trade Intelligence App

> **Live Application:** [Launch on Streamlit Community Cloud](https://un-comtrade-analytic-fv7cbcznfgyihjnk26wvza.streamlit.app/)  
> **Data Pipeline, dbt, ML & Power BI Repo:** [SARBAH402/trade-pipeline](https://github.com/SARBAH402/trade-pipeline)  
> **Model & Evaluation Registry:** [LESSONED/comtrade-models on Hugging Face](https://huggingface.co/LESSONED/comtrade-models)

A containerized, 4-tab Streamlit web application serving descriptive trade analytics, live machine learning inference, prescriptive logistics playbooks, and holdout model audits over ~1.2 million UN Comtrade records (2018–2023) across **Petroleum, Gold, Wheat, Coffee, and Rice**.

For the full data ingestion workflow, dbt SQL models, Power BI dashboard, and model training pipelines, see the companion repository: **[SARBAH402/trade-pipeline](https://github.com/SARBAH402/trade-pipeline)**.

---

## Application Modules

| Tab | Module | What It Does |
| :--- | :--- | :--- |
| **Overview** | `src/tab_overview.py` | Displays interactive trade KPIs (Capital Flow, Metric-Ton Volume, Volume-Weighted Unit Price) with latest-year YoY comparisons (`2023 vs 2022`), commodity breakdowns, and freight trends via DuckDB and Plotly. |
| **Predictor** | `src/tab_predictor.py` | Runs live inference from cached `.joblib.gz` bundles—including Freight Sensitivity valuation (**XGBoost**), Corridor Shock forecasting (**Ridge Regression**), and Z-Score corridor segmentation (**GMM**). |
| **Decisions** | `src/tab_decisions.py` | Translates model outputs into three operational trade and freight playbooks. |
| **Audit** | `src/tab_audit.py` | Renders holdout actual-vs-predicted diagnostics directly from pre-computed Hugging Face Parquets alongside explicit modeling caveats. |

---

## Serving Architecture

* **Inference vs. Audit Split (`src/data_loader.py`):** Serialized `.joblib.gz` pipelines load once via `@st.cache_resource` for live predictions, while holdout evaluation files (`reg`, `ts`, `clust` Parquets) load via `@st.cache_data` so the app avoids re-scoring test sets on startup.
* **Runtime Secret Handling:** `get_hf_token()` reads `HF_TOKEN` from Streamlit Secrets on Community Cloud or from `os.getenv("HF_TOKEN")` inside Docker, keeping credentials out of Git and the container image.
* **Pinned Runtime:** Built on `python:3.11-slim` with `libgomp1` for XGBoost and exact ML dependency pins (`requirements.txt`) to keep serialized `.joblib.gz` models reproducible across environments.

---

## Run Locally

### Option 1: Docker (Recommended)

```bash
git clone [https://github.com/SARBAH402/comtrade-analytic-app.git](https://github.com/SARBAH402/comtrade-analytic-app.git)
cd comtrade-analytic-app

docker build -t comtrade-app .
docker run --rm -p 8501:8501 -e HF_TOKEN="hf_your_read_token" comtrade-app
```

Open `http://localhost:8501` in your browser.

### Option 2: Local Python 3.11 Environment

```bash
git clone [https://github.com/SARBAH402/comtrade-analytic-app.git](https://github.com/SARBAH402/comtrade-analytic-app.git)
cd comtrade-analytic-app

pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` locally (already excluded in `.gitignore`):

```toml
HF_TOKEN = "hf_your_read_token"
```

Then start the app:

```bash
streamlit run app.py
```

---

## Repository Structure

```text
├── app.py                   # 4-tab Streamlit entrypoint
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # HF Hub downloader, dual HF_TOKEN lookup & Streamlit caches
│   ├── tab_overview.py      # Executive KPIs & Plotly visuals
│   ├── tab_predictor.py     # Live XGBoost, Ridge & GMM inference controls
│   ├── tab_decisions.py     # Prescriptive logistics & trade playbooks
│   └── tab_audit.py         # Holdout evaluation diagnostics & caveats
├── .streamlit/config.toml   # Dark theme configuration
├── Dockerfile               # Python 3.11 container image & healthcheck
├── requirements.txt         # Pinned serving dependencies
├── .dockerignore
├── .gitignore
└── README.md
```