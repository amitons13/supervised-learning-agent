# Supervised Learning Agent

Train a classification agent on a labeled CSV, score new rows, and export metrics. The CLI uses a local LangGraph harness to call a local MCP server. TabPFN runs on your computer. After setup, the demo works offline.

## 1. Download and open the project

1. On GitHub, choose **Code → Download ZIP**.
2. Right-click the ZIP and choose **Extract All**.
3. Open PowerShell and go to the extracted folder that contains `pyproject.toml`. Use the actual folder name. GitHub often adds `-main` to it.

```powershell
Set-Location "$env:USERPROFILE\Downloads\supervised-learning-agent-main"
```

## 2. Set up once

Install [Python 3.12](https://www.python.org/downloads/) for Windows if you need it. Check that `py -3.12 --version` works.

Create a virtual environment and install the CLI from the project folder.

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install .
```

Download the TabPFN V2 model weights into the project's local cache. This and the package install use the internet.

```powershell
New-Item -ItemType Directory -Force ".\.tabpfn-models" | Out-Null
$checkpoint = 'tabpfn-v2-classifier-finetuned-zk73skhh.ckpt'
$weights = Join-Path ".\.tabpfn-models" $checkpoint
if (!(Test-Path -LiteralPath $weights)) {
    $download = "$weights.download"
    curl.exe --fail --location --output $download "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/$checkpoint"
    if ($LASTEXITCODE -ne 0) { throw 'TabPFN download failed. Retry before running the demo.' }
    Move-Item -LiteralPath $download -Destination $weights
}
```

Copy the included synthetic CSVs to `Data`. The commands preserve files that already have the sample names.

```powershell
New-Item -ItemType Directory -Force ".\Data" | Out-Null
if (!(Test-Path ".\Data\sample-train.csv")) {
    Copy-Item ".\example\train.csv" ".\Data\sample-train.csv"
}
if (!(Test-Path ".\Data\sample-predict.csv")) {
    Copy-Item ".\example\predict.csv" ".\Data\sample-predict.csv"
}
```

## 3. Start each PowerShell session

From the extracted project folder, run the following commands. The alias lets you use the CLI by name in this window.

```powershell
Set-Alias -Name supervised-learning-agent -Value "$PWD\.venv\Scripts\supervised-learning-agent.exe"
$env:TABPFN_MODEL_CACHE_DIR = "$PWD\.tabpfn-models"
$env:HF_HUB_OFFLINE = '1'
```

## 4. Run the demo

**Train.** The training CSV includes the target column and its known labels. Wait for the progress to reach 100% and for the training confirmation.

```powershell
supervised-learning-agent create sample-demo --description "Sample classification demo" --train-csv ".\Data\sample-train.csv" --target label
```

The saved agent is in `.supervised-learning\sample-demo\`. Use a fresh agent name for a new training run. Names can use lowercase letters, digits, and hyphens.

**Predict.** The input CSV has the predictor columns from training. The target column can be absent. Progress reaches 100% when the predictions CSV is saved.

```powershell
supervised-learning-agent predict sample-demo --csv ".\Data\sample-predict.csv"
```

Open `Data\sample-predict_predictions.csv` to see the original rows, a predicted label, and the probability of each class.

**Export metrics.** The command prints only the full path of the generated CSV.

```powershell
supervised-learning-agent metrics sample-demo
```

Open `Data\sample-predict_predictions_metrics.csv`. It has two columns, `metric` and `value`. Accuracy, precision, recall, and F1 come from labeled rows set aside during training. The latest prediction batch adds the number scored and the counts per predicted class. If the prediction file contains known labels, the report also includes batch evaluation.

## Use your own data

- Put your training and prediction CSVs in `Data`. Replace the two sample filenames in the demo commands.
- Set `--target` to the exact name of the label column, such as `is_fraud`. Use the same agent name for all three commands.
- Use comma-separated UTF-8 files with headers. Blank input values are supported. Training requires at least two classes and enough labeled rows to evaluate each class.
- If multiple rows belong to one entity, pass a grouping column at training time. For example, add `--group-column invoice_number` to keep lines from the same invoice together during evaluation. The grouping column is excluded from the model inputs.
- To use a local TabPFN checkpoint you already have, pass `--model-path` with its file path during `create`.

To score one row, use `--row-json` in place of `--csv`. For example, in PowerShell 7:

```powershell
supervised-learning-agent predict sample-demo --row-json '{"signal":44,"region":"west","activity":9}'
```

## Publish the repo

Publish the folder containing `pyproject.toml`, the `supervised_learning_agent` source folder, `example`, and this README. The included example CSVs are synthetic. The `.gitignore` excludes `Data`, local model weights, trained agents, the virtual environment, and generated reports.
