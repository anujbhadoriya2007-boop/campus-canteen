# Campus Canteen Demand Forecasting

A local MLOps project for a one-day classroom competition. Estimate weekday lunch sales from expected attendance, teaching day and event status. All sales are simulated. Recorded sales serve as a proxy for demand, assuming lunch never sells out.

## Run in VS Code on Windows

Install Python 3.11 or newer. Extract the ZIP, open the folder containing app.py in VS Code, open Terminal, and run these commands in PowerShell.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed in the terminal. Install the dependencies before the competition. The app works offline after installation. On subsequent launches use just the last command.

## Three-minute walkthrough

1. **0:00–0:40** Open Plan lunch. Choose Friday and 500 students. Read the forecast, then toggle Campus event. Explain why version 1 gives the same answer every time. It always predicts the median of 80 training days.
2. **0:40–1:40** Open Model training. Click Train with the new week. The pipeline checks the CSVs, adds five days, fits a linear regression, and compares it with the serving model on the same 20 later dates. Read the average errors in plates. Only a strictly smaller error promotes the candidate.
3. **1:40–2:30** Return to Plan lunch. Show the active version. Toggle Campus event again and compare both predictions. Point to a day where the forecast line differs from actual sales.
4. **2:30–3:00** Re-run training and show the unchanged run count. Restarting the app also preserves the active version. The SQLite registry records model coefficients, training size, evaluation score, promotion outcome and dataset fingerprints.

## How to explain the choices

- **Why a chronological split?** Forecasting uses past observations to predict later days. The five added days come before every evaluation date.
- **What is MAE?** If lunch forecasts miss by 4 and 10 plates, their mean absolute error is 7 plates. Every plate of over- or underprediction has equal weight.
- **What makes this MLOps?** Training, validation, version tracking, evaluation and the serving decision form a repeatable pipeline. A transaction records each release, and a duplicate batch cannot create another version.
- **What remains to test?** The scores describe simulated data. A real pilot needs actual attendance estimates available before lunch, stockout records, and fresh evaluation dates after model selection.

## Project files

- app.py contains the Streamlit interface.
- pipeline.py contains validation, NumPy least-squares fitting, scoring, promotion and SQLite persistence.
- data/ contains the three ready-to-use CSVs. generate_sample.py reproduces them with seed 17.
- registry.sqlite3 is created on first launch. For a fresh demonstration after rehearsal, stop the app and rename the database to registry-rehearsal.sqlite3, then restart. This keeps the rehearsal results.
