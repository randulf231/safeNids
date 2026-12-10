# SafeNIDS: Adversarial Robustness of a Deep Modbus/TCP Intrusion Detector

Code, experiment logs and paper for *SafeNIDS* (CIS513/613, Group G_C: Randulf Koko Yancy Jr and Matthew
Oluwabusayo Opoola). We build per-packet labels for CIC-Modbus-2023, train an MLP detector, attack it with
protocol-constrained FGSM, PGD (ours and ART) and Wasserstein attacks, and compare no defense, noise injection
and adversarial training over five seeds. Adversarial packets are rebuilt with Scapy and checked to be valid
Modbus/TCP.

- Paper: `paper/main.tex` (IEEEtran) and `refs.bib`; Word copy in `docs/SafeNIDS-paper-draft.docx`
- Execution traces: `experiments/` (every number in the paper comes from these files)
- Tests: `python -m pytest -q` (with `PYTHONPATH=src`)

IEC 61850 is out of scope (listed as future work in the paper).

## Dataset

CIC-Modbus-2023 is not included. Download it from the Canadian Institute for Cybersecurity
(https://www.unb.ca/cic/datasets/modbus-2023.html) and unpack it into `data/raw/cic-modbus-2023`, so that
`data/raw/cic-modbus-2023/Modbus Dataset/` exists.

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

## First step: inspect a labeled CSV

The dataset is not included in this repository. Keep downloaded data in
`data/raw` (that directory is git-ignored) and do not commit it. The initial
audit command supports CSV files; if the official Modbus release is a packet
capture or another format, inspect its accompanying documentation before
choosing a parser.

From PowerShell, run:

```powershell
$env:PYTHONPATH = ".\src"
python -m nids.audit .\data\raw\your-dataset.csv --label-column Label
```

Replace `your-dataset.csv` and `Label` with the actual filename and target
column. The tool reports the file schema, class counts, missing values, and
duplicate rows. It does not alter the dataset or produce model metrics.

## Building labeled data from CIC-Modbus-2023

CIC-Modbus-2023 ships packet captures and attack-tool logs, not a labeled
table. Unpack the archive into `data/raw/cic-modbus-2023`, then build
per-packet labeled CSVs:

```powershell
$env:PYTHONPATH = ".\src"
python -m nids.build_dataset data\raw\cic-modbus-2023 data\processed\modbus --glob "**/*.pcap.gz"
```

Use `--glob` to process a subset (paths are relative to `Modbus Dataset`) and
`--modbus-only` to drop non-Modbus packets. Each capture becomes
`<capture>.labeled.csv.gz`, and `summary.json` records label counts and how
many attack windows were matched in each capture.

How labels are assigned (`src/nids/labeling.py`):

- Log timestamps match capture timestamps (median offset 0.000 s on
  compromised-scada / IED1A), so each logged attack becomes a time window from
  its start line to its "Complete" line. A start without an end lasts 1 s.
- Compromised SCADA: a Modbus packet gets that attack's label if it falls in
  the window (±0.5 s) and is a request to the logged target or a response
  from it.
- Compromised IED: the logged target is the polling HMI, and the attack is in
  the replies of IED1B (`185.175.0.5`). Replies from IED1B to the target that
  carry the logged TransactionID inside the window are attacks. The HMI's own
  requests stay benign.
- External scenario: every packet to or from the attacker `185.175.0.7` is an
  attack.
- `benign/` captures are all benign.

## Features, split and baseline detector

```powershell
$env:PYTHONPATH = ".\src"
python -m nids.features data\processed\modbus data\processed\features
python -m nids.train data\processed\features experiments\runs\mlp_seed0 --seed 0
```

`nids.features` adds conversation context to every packet (time since the
previous packet, reply latency, packets in the last second, TransactionID
jump), keeps all rare attacks, samples 5 % of benign and 10 % of brute-force
packets, removes days whose attack log is unreadable, splits each scenario by
time (70 / 15 / 15) and drops duplicate copies within each split.

`nids.train` trains an MLP (standardization is the first layer, so the model
takes raw feature values) with class-weighted cross-entropy and early stopping
on validation macro-F1. It writes `model.pt` and `metrics.json` into the run
folder.

## Defense grid, attacks and checks (reproduces the paper)

All commands run from the repository root with `$env:PYTHONPATH = ".\src"` (PowerShell) or
`export PYTHONPATH=src` (bash). Each writes JSON into `experiments/`.

```powershell
# 3 defenses x 5 seeds: train + FGSM/PGD sweep (resumable) -> experiments/runs/<defense>_seed<k>
python -m nids.grid data\processed\features experiments\runs --seeds 0 1 2 3 4 --workers 2
python -m nids.summarize data\processed\features experiments\runs experiments\defense_summary.json

# per seed k = 0..4
python -m nids.robust_check data\processed\features experiments\runs experiments\robust_check --seed k      # targeted PGD-100, transfer
python -m nids.art_check data\processed\features experiments\runs experiments\art_check --seed k           # ART PGD cross-check
python -m nids.wasserstein_check data\processed\features experiments\runs experiments\wasserstein --seed k  # Wasserstein attack
python -m nids.sender_split data\processed\features experiments\runs experiments\sender_split --seed k      # attacker- vs victim-sent

# once
python -m nids.seed_analysis data\processed\features experiments\runs experiments\seed_analysis.json
python -m nids.scapy_check data\processed\features experiments\runs data\processed\modbus "data\raw\cic-modbus-2023\Modbus Dataset" experiments\scapy_check --seed 0 --n 300
python -m nids.figures experiments paper\figures
```

`experiments/scapy_check/original.pcap` and `adversarial.pcap` hold 600 rebuilt packets; open them in
Wireshark with the display filter `mbtcp`.

The paper's Word copy is rebuilt with `python paper/build_docx.py` (needs pandoc via `pypandoc`).

## Web app (SafeNIDS)

The app has two parts: a Python **FastAPI** backend (`src/nids/api.py`) that
serves the pipeline's results and runs the trained model, and a **React +
TypeScript** frontend (`web/`, built with Vite). Start each one in its own
terminal from the repository root.

Backend (http://localhost:8000; interactive API docs at /docs):

```powershell
.venv\Scripts\python -m uvicorn nids.api:app --app-dir src --port 8000
```

Frontend (http://localhost:5173). Run `npm install` once first:

```powershell
cd web
npm install
npm run dev
```

Open **http://localhost:5173**. The frontend forwards `/api` calls to port
8000. Screens: Overview, Data, Detector (with a live check that classifies
real test packets through the API), Attack Lab and Defense & Results. Every
number comes from the pipeline's output files.

### Live site (GitHub Pages)

https://randulf231.github.io/safeNids/ is a static build of the same app: no Python backend, so every
number is read from JSON files exported from the API, and the live check picks from real test packets the
model already classified. After retraining, refresh them and push; the workflow in
`.github/workflows/pages.yml` rebuilds the site:

```powershell
$env:PYTHONPATH = ".\src"
python -m nids.export_static web\publicpi-static --samples 16
cd web; npm run build:pages   # local check; preview with: npx vite preview --mode pages
```

Team photos are not published on the static site, and uploads only work with the local backend.

`app/dashboard.py` is an earlier Streamlit prototype of the same screens and
is no longer needed.

Known limitations:

- `compromised-scada/attack logs/03-21-2023/03-21-2023-1-original.csv` has
  lost its date and hour, so its 8,306 rows are dropped. Those rows include
  4,128 brute-force attacks that cannot be placed in time, so all
  compromised-SCADA packets from 2023-03-21 are left out of the model data.
- Normal polls that happen to fall inside an attack window get the attack
  label.
- TCP handshake and ACK packets of attack connections stay `benign`. Model on
  Modbus packets (`is_modbus == 1`).
- Delay-response, false-data-injection and replay packets look like normal
  packets one at a time. Detecting them needs timing or value context, not
  single-packet fields.
- The same traffic can appear in more than one capture (per-device captures
  and substation-wide or network-wide ones). Split train and test data by
  capture or by time, never by random row, or the test set will leak.
