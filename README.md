# Smart Grid NIDS Adversarial Robustness

Reproducible research workspace for adversarial robustness assessment of deep-learning network intrusion detection systems in IEC 61850 and Modbus smart-grid networks.

## Setup

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Project structure

- `data/raw`: original datasets and packet captures
- `data/processed`: reproducible processed datasets
- `src`: dataset, model, attack, defense, and evaluation code
- `experiments`: configuration and execution logs
- `results`: tables, plots, and statistical summaries
- `paper`: manuscript sources
