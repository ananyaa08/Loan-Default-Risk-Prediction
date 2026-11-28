# Loan Default Risk API

A FastAPI service wrapping the XGBoost loan default model from
`Minor_Project_4.ipynb`, deployable as a live REST endpoint.

## 1. Local setup

```bash
pip install -r requirements.txt
```

Place your `credit_risk_dataset.csv` in this folder, then train and save
the model:

```bash
python train_model.py
```

This prints accuracy/precision/recall/F1 and writes `model.pkl` and
`feature_columns.pkl`.

## 2. Run the API locally

```bash
uvicorn main:app --reload
```

Open **http://127.0.0.1:8000/docs** — this is an interactive Swagger UI
where you can send test requests directly in the browser. No frontend
needed for a demo.

Example request to `/predict`:

```json
{
  "person_age": 28,
  "person_income": 55000,
  "person_home_ownership": "RENT",
  "person_emp_length": 4.0,
  "loan_intent": "EDUCATION",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.18,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 5
}
```

Example response:

```json
{
  "default_probability": 0.1432,
  "predicted_class": 0,
  "risk_label": "Low Risk"
}
```

## 3. Deploy for free (Render)

1. Push this folder to a GitHub repo (include `model.pkl` and
   `feature_columns.pkl` — commit them, they're small).
2. Go to [render.com](https://render.com) → New → Web Service → connect
   your repo.
3. Settings:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Deploy. Render gives you a public URL like
   `https://loan-default-api.onrender.com` — `/docs` on that URL is your
   live demo.

(Railway works the same way if you prefer it over Render.)

## Notes

- Free-tier Render apps sleep after inactivity and take ~30s to wake on
  the first request — mention this if you demo it live.
- `feature_columns.pkl` exists so that a single incoming request (which
  won't contain every category value from training) gets one-hot
  encoded into the *same* column layout the model expects.
