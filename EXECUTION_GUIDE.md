# Run the project on a Windows laptop

## 1. Set up the folder in VS Code

1. Download and extract `Global_Health_Risk_Analysis_Sprint4.zip` to a folder such as `Documents\Projects`. Open the inner `Global_Health_Risk_Analysis` folder in VS Code. The VS Code terminal should show the directory containing `app.py` and `params.yaml`.
2. Install Python 3.12 using [Python.org](https://www.python.org/downloads/). Install the Python extension in VS Code. Open **Terminal → New Terminal** and choose PowerShell.
3. Run the following in the project root. Use **Python: Select Interpreter** in the VS Code Command Palette and select `myenv\Scripts\python.exe`.

```powershell
py -3.12 --version
py -3.12 -m venv myenv
.\myenv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest tests -v
```

The extracted folder has the official model and prepared data. If you moved the supplied original CSV, put it back at `data\raw\Global Health Statistics.csv`. A downloaded copy named `Global Health Statistics(1).csv` can be renamed to that filename.

## 2. Launch the mentor demo

In a PowerShell terminal at the project root, activate `myenv` and launch the app. Keep the terminal open while you use it.

```powershell
.\myenv\Scripts\Activate.ps1
python main.py --mode prediction
```

Open [localhost:8501](http://localhost:8501). Choose **Prediction**, keep the default values, and click **Predict prevalence**. The estimate should be 10.063% (rounded). It is the training mean for the selected model. Check **Model performance** for the held-out scores and **Local prediction monitoring** for the logged event. Use Ctrl+C to stop the server.

## 3. Open MLflow in a second terminal

```powershell
.\myenv\Scripts\Activate.ps1
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open [localhost:5000](http://localhost:5000) and select `Global_Health_Prevalence_Prediction` for official runs or the experiment ending in `_Demo` for rehearsal runs. Expand a tunable model's run to inspect its trials. Run the command from the project root so local artifact paths resolve. Keep this terminal open while inspecting the dashboard.

## 4. Reproduce training when needed

The delivered pipeline can already predict. To run the shorter mentor rehearsal, open a third terminal and use:

```powershell
.\myenv\Scripts\Activate.ps1
python main.py --mode demo
```

This samples 10,000 records only from the original training partition. It fits on 8,000, evaluates on 2,000 and writes `demo_outputs\` plus a separate MLflow experiment. The final holdout and official model are reserved for full mode.

To reproduce official training, use DVC from the project root. The ZIP already includes initialized DVC metadata. The first command initializes the Git repository for the extracted copy. `dvc add` populates its local raw-data cache. The ingested CSV is generated at the first stage.

```powershell
git init
dvc add 'data/raw/Global Health Statistics.csv'
dvc dag
dvc repro
dvc status
dvc metrics show
```

`dvc repro` uses `params.yaml` and runs stages that need work. Use `dvc repro --force` for a full rerun. The equivalent Python entry point is `python main.py --mode full`. Use one full command at a time. The final metrics are written to `reports\metrics.json`. Expect five model rows and 30 Optuna trials. Training time depends on the laptop. Changes to the target, sample size, seed or split ratio are rejected against the approved contract.

## Troubleshooting

| Symptom | What to check |
|---|---|
| `python` or `py` is missing | Install Python 3.12, reopen PowerShell and check `py -3.12 --version`. |
| PowerShell blocks activation | Run commands with `.\myenv\Scripts\python.exe` directly. For DVC, an alternative is to add `myenv\Scripts` to PATH for this terminal only with `$env:Path = "$(Resolve-Path .\myenv\Scripts);$env:Path"`. |
| VS Code uses another interpreter | Select `myenv\Scripts\python.exe` and check `python -c "import sys; print(sys.executable)"`. |
| Missing dependency | Rerun `python -m pip install -r requirements-dev.txt` with the selected interpreter. |
| File or directory missing | Run `Get-Location` and `Get-ChildItem`. Use the extracted project root and the raw path above. |
| Pickle fails to load | Verify model and schema are in `models\`. Reinstall `requirements.txt` in the intended Python 3.12 environment. |
| Port busy | Use `python -m streamlit run app.py --server.port 8503` or change MLflow to `--port 5001` and open the matching address. |
| Docker cannot connect | Open Docker Desktop and verify `docker version` shows a Server section. See the deployment guide. |
