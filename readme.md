# TrustMed

TrustMed — Explainable AI for multi-disease prediction.

## Structure
- `data/` : datasets (CSV)
- `notebooks/` : Jupyter notebooks
- `src/` : code (utils, training, explainability, app)
- `models/` : saved models and scalers
- `results/` : plots and output files

## Quick start
1. Create & activate virtual env
2. `pip install -r requirements.txt` (or `pip install tensorflow shap lime streamlit pandas scikit-learn`)
3. Put dataset CSVs in `data/`
4. Train: `python src/train_model.py`
5. Explain: `python src/explain.py`
6. Run demo: `streamlit run src/app_streamlit.py`
