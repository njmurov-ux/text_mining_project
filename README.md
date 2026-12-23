# Evidence verification and calibrated uncertainty for multi-hop QA

Course project for an MSc in Statistics and Machine Learning. The scientific question is whether textual evidence and a small statistical model can detect incorrect intermediate answers in two-hop question answering, and whether that signal is worth a single retry. Phases 0–2 are implemented: repository, MuSiQue preparation, retrieval, and the reader pipeline. The 4B reader pilot is intended for a Kaggle T4. It has not been treated as completed on the local 6 GB GPU.

Negative results are in scope. Do not tune prompts or thresholds on the held-out evaluation split.

## Pinned revisions

The held-out run used these frozen snapshots. Dataset, dense-retriever, and reader revisions are in `configs/base.yaml`. All five identifiers are recorded in `artifacts/phase5/phase5_manifest.json`.

| Component | Identifier | Revision |
| --- | --- | --- |
| Dataset | MuSiQue-Ans, mirror `bdsaglam/musique` | `22873a405dd809893b22ada0b499299fb612d2df` |
| Dense retriever | `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| Reranker | `BAAI/bge-reranker-base` | `2cfc18c9415c912f9d8155881c133215df768a70` |
| Reader and tokenizer | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Retrieval corpus | training and validation paragraphs | `20e30986060724f3` |
| Split seed | `splits_v1.json` | `20261217` |

The reranker model card is at https://huggingface.co/BAAI/bge-reranker-base.

## Layout

```
configs/          experiment settings (pilot, calibration, development, evaluation)
notebooks/        Kaggle execution notebook and CPU analysis notebook
src/              data, retrieval, reader, evaluation, pipeline
scripts/          download is not required if the jsonl files are already present
tests/            unit tests that do not load a language model
artifacts/        manifests, metrics, cached embeddings, predictions
research/         methodology, literature notes, dataset analysis, pilot report
```

Raw MuSiQue files and model weights stay outside the repository. On this machine they are under `D:\text_mining_cache` when that directory exists. Override with `TEXT_MINING_CACHE_DIR` and `MUSIQUE_DATA_DIR`. On Kaggle, inputs are read from `/kaggle/input` and outputs are written to `/kaggle/working`.

## Reproduce the pilot preparation

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:MUSIQUE_DATA_DIR = "D:\text_mining_cache\musique"
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --config configs\pilot.yaml
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_pilot.py --config configs\pilot.yaml
```

`prepare_dataset.py` refuses to overwrite `artifacts/manifests/splits_v1.json` unless `--force` is passed. The current manifest was regenerated once, before any reader output existed, because the first allocator locked the pilot onto two answer types. That discarded draw is described in `research/research_log.md`.

`run_pilot.py` compares BM25, and dense retrieval when `sentence-transformers` can load `BAAI/bge-small-en-v1.5`, on the pilot and development questions. It selects the retriever by gold-bridge recall@3 on the development split only. It then runs the reader on the 40 pilot questions. `--skip-reader` compares retrievers without loading the language model. The held-out evaluation ids are not read.

Completed reader rows are appended to `artifacts/predictions/pilot_reader_v1_for_subject_v1.jsonl` and are not recomputed.

## Kaggle

Selecting **Existing Jupyter Server** in Cursor and pasting the Kaggle Jupyter URL attaches the remote kernel. It does not upload the repository. The first code cell fails with a missing `/kaggle/working/text_mining_project` until the files are on that session.

1. On Kaggle, create or open a notebook with Accelerator set to GPU T4 and Internet turned on. Start the session, then copy its Jupyter server URL into Cursor. Do not put that URL, or any token, in the notebook, the research log, or a committed config.
2. Zip this repository without `artifacts/cache/`, virtual environments, and `__pycache__`. The archive must contain `artifacts/manifests/splits_v1.json`. A ready archive for this machine is `D:\text_mining_cache\kaggle_upload\text_mining_project.zip`.
3. The address Kaggle labels for VS Code or Cursor ends in `/proxy`. That path is the editor API and returns 404 in a browser. Windows File Explorer cannot open it. To reach the file browser, paste the same address into Chrome and change the final `/proxy` to `/lab`. Upload the zip there into `/kaggle/working` and extract it so `/kaggle/working/text_mining_project/src` exists. In a Jupyter terminal:

```bash
cd /kaggle/working && unzip -o text_mining_project.zip
```

4. Return to Cursor and run `notebooks/kaggle_experiments.ipynb` from the top. The first code cell should print `ROOT /kaggle/working/text_mining_project`. Later cells install missing packages, report the GPU, run a 4-bit smoke test, download MuSiQue if it is not attached, and run the 40-question pilot. Stop if the smoke test fails. Do not resample the splits.
5. Download `/kaggle/working/pilot_artifacts.zip` from the Jupyter file browser before the session ends. Interactive session files are not a permanent archive. For a longer unattended run, the same scripts can be submitted with the Kaggle CLI (`kaggle kernels push`) after you create a local `kaggle.json` that is not committed.

The reader configuration is 4-bit NF4 with FP16 compute. BF16 is not requested, because a T4 does not run BF16 efficiently. The intended model is `Qwen/Qwen3-4B-Instruct-2507`. If that model cannot be loaded, stop and record the error. Do not silently switch models and keep the same run id.

## What is not run yet

Uncertainty models (`src/uncertainty.py`) and error recovery (`src/recovery.py`) raise an error if called. The NLI model is not downloaded. Calibration, development reader runs, and the 400-question evaluation wait on a reviewed pilot.
