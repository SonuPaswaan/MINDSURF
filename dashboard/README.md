# MindSurf Dashboard — Run instructions (Windows PowerShell)

This document shows how to run the Streamlit dashboard on Windows using the project's virtual environment.

Prerequisites
- Windows PowerShell (you are using PowerShell v5.1)
- Python 3.12 (project venv was created with Python 3.12)

Steps

1. Open PowerShell and change to the `dashboard` directory:

```powershell
cd "E:/college Project/MindSurf/dashboard"
```

2. Activate the project's virtual environment (created at the repo root `.venv`):

```powershell
# If you haven't created the venv, create it from repo root first:
# cd "E:/college Project/MindSurf"
# python -m venv .venv

# Activate the venv (PowerShell)
& "E:/college Project/MindSurf/.venv/Scripts/Activate.ps1"

# After activation, your prompt should show (.venv) at the start.
```

3. Install dependencies (only if not already installed):

```powershell
python -m pip install -r "E:/college Project/MindSurf/dashboard/requirements.txt"  # if you have a requirements file
# or install streamlit directly
python -m pip install streamlit
```

4. Run the Streamlit app

Option A — recommended (uses the venv Python directly, avoids PATH issues):

```powershell
# From the dashboard folder
& "E:/college Project/MindSurf/.venv/Scripts/python.exe" -m streamlit run app.py
```

Option B — use the `streamlit` console script after activating the venv (if Activate.ps1 has been run):

```powershell
# With venv activated
streamlit run app.py
```

Notes / Troubleshooting
- If PowerShell refuses to run `Activate.ps1` due to execution policy, run PowerShell as Administrator and set policy temporarily:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
# then re-run the Activate command above
```

- If `streamlit` still reports "not recognized", use Option A above which calls Streamlit via the venv Python directly.

- If you prefer not to use the project's `.venv`, ensure Streamlit is installed in the Python you intend to use and that the Python `Scripts` directory is on PATH.

- If you see errors connecting to MongoDB when running backend or dashboard, ensure `backend/.env` has the correct `MONGO_URI` and your network/DNS allows SRV lookups (try `nslookup -type=SRV _mongodb._tcp.cluster0.xazxgrz.mongodb.net`).

That's it — open the printed URL (http://localhost:8501) in your browser after Streamlit starts.