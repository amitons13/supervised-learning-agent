# Supervised Learning Agent

Train a classification agent on a labeled CSV, score new rows, and export metrics. The CLI uses a local LangGraph harness to call a local MCP server. TabPFN runs on your computer. After setup, the demo works offline.

## What this solves

When you already have labeled rows in a CSV, such as invoices marked for fraud, you still need to check the data, estimate how well predictions generalize, and score new rows the same way each time. This tool turns those steps into three local commands.

- `create` checks the CSV, sets up a named classifier, and evaluates it on labeled rows held aside for testing.
- `predict` scores one row or a batch and writes the predicted class and class probabilities to a new CSV for a batch.
- `metrics` exports the test results and latest batch counts to a two-column CSV. Measuring accuracy on the latest batch requires its actual labels.

## How tabular foundation models work

### Pretraining across many tasks

TabPFN is a **prior-data fitted network**. Each pretraining task is a table with input columns, a target, and a split between labeled examples and rows whose labels the model must predict. Many of these tables are simulated. A task generator, called the **prior**, varies the relationships between columns and the noise in the data. Structural causal models are one way to generate those relationships. During pretraining, the transformer updates its weights to assign higher probabilities to the correct labels across the sampled tasks. [Molnar, *Tabular Foundation Models*, chapters 3 and 5 (PDF)](https://tabularfoundationmodels.com/downloads/tabular-foundation-models-christoph-molnar-A4.pdf#page=25)

### From a table to predictions

At prediction time, TabPFN receives the labeled examples and the new rows together. The known labels provide the **context**, and the target values for the new rows are unknown. A useful way to describe the transformer is in three steps.

1. **Embed.** Turn features and available labels into vectors the network can process.
2. **Transform.** Use attention across features and rows to update those vectors with information from the table and the labeled examples.
3. **Decode.** Turn the representation of each new row's target into class scores and probabilities.

This is **in-context learning**. The labeled examples change from one task to another while the pretrained weights stay fixed. The details of the embeddings and attention vary between model versions. [Molnar, *Tabular Foundation Models*, chapter 4 (PDF)](https://tabularfoundationmodels.com/downloads/tabular-foundation-models-christoph-molnar-A4.pdf#page=19)

### A Bayesian interpretation

If `D` contains the labeled examples and `x` is a new row, the model approximates `p(y | x, D)`, the probability of each possible label given the new row and the labeled examples. The prior describes the kinds of tasks seen during pretraining. The context supplies evidence about the task at hand. How well the resulting predictions generalize depends on the dataset, which is why this CLI evaluates on labeled rows it kept out of the context. [Molnar, *Tabular Foundation Models*, chapter 3 (PDF)](https://tabularfoundationmodels.com/downloads/tabular-foundation-models-christoph-molnar-A4.pdf#page=17)

## Solution architecture

The CLI starts a local MCP server process for each command. The LangGraph `StateGraph` determines which tools to call and in what order. Tool requests, progress updates, and results travel over standard input and output (stdio). TabPFN runs inside the MCP process using the local checkpoint.

```mermaid
flowchart TD
    CLI["PowerShell CLI"] --> Graph["LangGraph workflow"]
    Graph -->|"Tool requests over stdio"| MCP["Local MCP server"]
    MCP -.->|"Progress and results"| Graph
    Inputs["Training CSV or prediction input"] --> MCP
    MCP -->|"Fit and score"| Model["TabPFN classifier"]
    Weights["Local TabPFN checkpoint"] --> Model
    MCP <-->|"Read and write"| State["Saved state for each named agent"]
    MCP --> Files["Prediction and metrics CSVs"]
```

| Command | MCP tools | Data flow |
| --- | --- | --- |
| `create` | `prepare_training_csv` → `train_classifier` | Validate the CSV, drop rows with missing labels and exact duplicates, and reserve labeled rows for evaluation. Save the fitted context, expected columns, and evaluation results. |
| `predict` | `predict` | Load the saved classifier, check the input columns, and score the new rows. For a batch, write a new predictions CSV and save a summary. |
| `metrics` | `get_metrics` | Read saved evaluation results and the latest batch summary, write the two-column report, and return its path. |

Each named agent has a folder under `.supervised-learning` with its settings, its fitted TabPFN state, and its latest batch summary when available. The foundation-model checkpoint is shared across agents. The saved state lets you close PowerShell after `create` and run `predict` or `metrics` later.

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

## Invoice fraud detection example

This example scores **invoice line items** for potential fraud. The [`invoice-fraud-detection`](invoice-fraud-detection/) folder contains two CSVs.

- [`historical_invoices.csv`](invoice-fraud-detection/historical_invoices.csv) contains past invoice line items labeled in the `is_fraud` column.
- [`test_invoice_data.csv`](invoice-fraud-detection/test_invoice_data.csv) contains new line items without fraud labels.

Complete the setup above, then run these commands from the repository root. Grouping by `invoice_number` keeps all line items from one invoice together when splitting historical data for evaluation.

```powershell
supervised-learning-agent create invoice-fraud --description "Flags potentially fraudulent invoice line items" --train-csv ".\invoice-fraud-detection\historical_invoices.csv" --target is_fraud --group-column invoice_number
supervised-learning-agent predict invoice-fraud --csv ".\invoice-fraud-detection\test_invoice_data.csv"
supervised-learning-agent metrics invoice-fraud
```

Open `invoice-fraud-detection\test_invoice_data_predictions.csv` to see the predicted fraud label and class probabilities for each line item. Open `invoice-fraud-detection\test_invoice_data_predictions_metrics.csv` for precision, recall, and other metrics from held-out historical invoices, plus the number of new rows scored and how many received each label. The new rows have no known outcome, so their report contains prediction counts.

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

## Future work

Expose the existing LangGraph and MCP workflow through an HTTP API. Another application could create a named classification agent by submitting a labeled CSV, an agent name and description, and the target column. The API could return a job ID so the caller can check progress while the agent is prepared and evaluated.

Once the agent is ready, callers could submit one row or a CSV for prediction and download the predictions and metrics. The API would reuse the same validation, TabPFN classifier, and saved agent state as the CLI.
