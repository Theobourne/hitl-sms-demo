HITL SMS Spam demo
===================

This repository demonstrates Human-in-the-Loop (HITL) active learning on a small
SMS spam classification task (binary: ham vs spam). The project includes a
Streamlit UI for interactive labeling and a script to run batch simulations.

Getting started
---------------
1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

2. Add the dataset (place one of these files in the `data/` directory):
- `spam.csv` (Kaggle format, columns `v1`,`v2`)
- `sms_spam.csv` or `SMSSpamCollection` from UCI

3. Run the Streamlit app:

```powershell
python -m streamlit run app.py
```

Interactive demo
----------------
- Use the **HITL Loop** tab to fetch uncertain SMS messages, correct labels,
  and retrain the model. The app shows a small learning curve as you add labels.
- Use the **Comparison** tab to see the HITL active-learning curve vs a random
  baseline (simulated).

Reproducible experiments
------------------------
You can run automated experiments that simulate a human annotator (optionally
with injected noise) and output averaged learning curves:

```powershell
python run_experiments.py --trials 5 --rounds 40 --k 10 --seed-size 50 --output results.json
```

This produces a JSON file with averaged F1 curves for the baseline and HITL.

Notes
-----
- The app and scripts assume the dataset lives in `data/`. See `src/data.py`
  for supported file names and formats.
- If you're on a locked-down Windows machine (Attack Surface Reduction), use
  `python -m pip install -r requirements.txt` to avoid `pip.exe` being blocked.

Next steps
----------
If you want, I can:
- Add a small downloader utility to fetch the SMS dataset automatically.
- Add label-noise simulation to the Streamlit UI so you can see how HITL
  recovers from noisy labels interactively.
- Swap in an image dataset (Dogs vs Cats) and adapt the UI to label images.

