# Event model app

Interactive page for the phyOS task-workflow event model (v2_5m): build a task's events and see what the
model predicts (next event, time to done, work needed) and flags (stalled, too little work, too fast,
no site visit, night work). Runs on CPU with ONNX Runtime. Trained on simulated data only.

Run locally: `pip install -r requirements.txt && streamlit run app.py`. Pages: **Try the model** (`model_page.py`) and **How it works** (`explain_page.py`).

Deploy: Streamlit Community Cloud, main file `app.py`, Python 3.12.
