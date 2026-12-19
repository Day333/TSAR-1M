<div align="center">

# TSAR-1M: A Million-Window Benchmark for Time Series Anomaly Reasoning

[![Dataset](https://img.shields.io/badge/Hugging%20Face-TSAR--1M-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/day3/TSAR-1M)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-B31B1B?logo=arxiv&logoColor=white)](#-citation)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](#installation)
[![License](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)

**1,000,133 windows** · **47 public datasets** · **17 + 7 anomaly categories** · **an analysis for every anomaly**

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="TSAR-1M overview">
</p>

**TSAR-1M** (**T**ime **S**eries **A**nomaly **R**easoning) asks a model not only *whether* a window is anomalous, but *what kind* of anomaly it is and *why*. Each anomalous window carries an anomaly category (`Action`) and a written analysis of its anomalous points (`Thought`); multivariate windows also name the channels involved (`Channels`) and the shape of the change (`Pattern`). A model sees only the window and its domain, and is scored on its category and its analysis.

## 📰 News

- **2026-12** — TSAR-1M is out on [Hugging Face](https://huggingface.co/datasets/day3/TSAR-1M), with the code for building it and for every experiment.
- The paper is coming soon on arXiv.

## ✨ Highlights

- **Scale.** 1,000,133 windows from 20 univariate and 27 multivariate public datasets (server, energy, medical, industrial, spacecraft, ...), split by time into train, validation and test, so no window crosses two splits.
- **Labels tied to the true anomaly.** The labeling LLM is told which points the source dataset marks as anomalous, and writes the category and an analysis of exactly those points.
- **Every label checked.** Categories, channels, patterns and the values cited in each analysis are checked against the window; a label that fails is sent back or rewritten.
- **Values and images.** Every window comes with a line plot, plus a period-folded image and an RP / GASF / MTF / GADF fusion (univariate) or a signature matrix (multivariate).

## 📦 Dataset

| Config | Sources | Train | Validation | Test | Categories |
|:--|--:|--:|--:|--:|:--|
| `uni` | 20 | 481,488 | 55,156 | 56,185 | Normal + 17 anomaly categories |
| `multi` | 27 | 329,552 | 39,605 | 38,147 | Normal + 7 anomaly categories |

```python
from datasets import load_dataset

uni = load_dataset("day3/TSAR-1M", "uni")
multi = load_dataset("day3/TSAR-1M", "multi")

sample = uni["test"][0]
print(sample["Source"], sample["Action"])
print(sample["Thought"])
```

<details>
<summary><b>Fields</b></summary>

| Field | Description |
|:--|:--|
| `Dataset`, `Index` | source dataset and index of the window in it |
| `Source` | domain of the series, given to the model |
| `Observation` | `uni`: list of values; `multi`: `"channel": [values]; ...` |
| `MaskLabel` | 1 at the time steps the source dataset marks as anomalous |
| `Label` | `Normal` or `Anomaly` |
| `Action`, `ActionID` | anomaly category |
| `Thought` | analysis of the window |
| `Channels`, `Pattern`, `PatternID` | `multi` only: channels involved and the shape of the change |
| `line_plot` | line plot of the window |
| `period_fold`, `fusion` | `uni` only: period-folded grayscale image; RP / GASF / MTF / GADF 2x2 image |
| `matrix` | `multi` only: signature matrix of the channels |

</details>

<details>
<summary><b>Anomaly categories</b></summary>

**Univariate:** Spike, Contextual Point, Spike Cluster, Transient Shock, Level Shift, Temporary Level Shift, Trend Change, Drift, Bump/Dip, Noise Burst, Variance Drop, Amplitude Change, Frequency Change, Phase/Timing, Waveform Shape, Flatline, Dropout.

**Multivariate:** Single-Channel, Multi-Channel, System-wide, Propagated, Correlation Break, Trend Divergence, Lag Change; the first four also give a univariate `Pattern`.

The definitions given to the models are in [`prompts/`](prompts).

</details>

### How it is built

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="TSAR-1M pipeline">
</p>

## 📊 Results

Test splits of TSAR-1M. **Acc**: Action accuracy; **M-F1**: Action macro-F1; **TS**: ThoughtSim, the similarity between the written analysis and the reference. 🖼️: rendered images given besides the values. ROCKET predicts only the Action.

| Model | 🖼️ | Uni Acc | Uni M-F1 | Uni TS | Multi Acc | Multi M-F1 | Multi TS |
|:--|:-:|--:|--:|--:|--:|--:|--:|
| ***Direct inference*** | | | | | | | |
| Qwen2.5-0.5B-Instruct | | 10.2 | 3.4 | 2.2 | 4.3 | 4.0 | 2.1 |
| Qwen3-0.6B | | 6.8 | 3.2 | 3.5 | 18.9 | 5.5 | 4.0 |
| Qwen2.5-7B-Instruct | | 19.9 | 9.8 | 9.1 | 13.8 | 7.3 | 17.4 |
| Qwen3-VL-2B-Instruct | ✓ | 13.2 | 7.5 | 7.0 | 10.3 | 8.5 | 17.4 |
| Qwen3.5-0.8B | ✓ | 16.9 | 7.6 | 6.5 | 9.2 | 8.2 | 13.1 |
| Qwen3.5-2B | ✓ | 18.3 | 8.0 | 9.4 | 16.0 | 10.4 | 16.7 |
| Qwen3.5-4B | ✓ | 33.1 | 17.7 | 13.6 | 25.2 | 15.1 | 20.1 |
| Qwen3.5-9B | ✓ | 33.9 | 19.7 | 16.2 | 31.7 | 17.3 | 22.5 |
| Qwen3.5-27B | ✓ | 36.1 | 21.8 | 13.1 | 48.2 | 21.6 | 19.6 |
| ***LoRA fine-tuning on TSAR-1M*** | | | | | | | |
| Qwen2.5-0.5B-Instruct | | 60.1 | 40.4 | 42.6 | 60.3 | 35.6 | 44.5 |
| Qwen3-0.6B | | **60.8** | **41.7** | **42.9** | 61.3 | **36.5** | **45.1** |
| Qwen3-VL-2B-Instruct | ✓ | 59.1 | 39.3 | 38.1 | 58.1 | 33.8 | 39.2 |
| Qwen3.5-0.8B | ✓ | 58.5 | 37.8 | 37.1 | 57.2 | 32.7 | 38.1 |
| Qwen3.5-4B (30% data) | ✓ | 58.1 | 37.2 | 36.3 | – | – | – |
| ***Supervised classifier*** | | | | | | | |
| ROCKET | | 52.0 | 27.9 | – | **61.9** | 32.9 | – |
| ***Grounded model*** | | | | | | | |
| Qwen3.5-0.8B grounded | ✓ | 57.3 | 35.8 | 35.1 | 56.1 | 30.7 | 35.9 |

## 🚀 Quick Start

### Installation

```bash
conda create -n tsar python=3.11 -y
conda activate tsar
pip install -r requirements.txt
```

Fine-tuning Qwen3.5 is several times faster with `pip install flash-linear-attention`.

### Evaluate a model

The scripts read TSAR-1M from the Hub by default (`--data day3/TSAR-1M`, or a local copy) and write predictions and metrics to `results/`.

```bash
python experiments/llm/infer.py --model Qwen/Qwen3-0.6B --kind uni
python experiments/mllm/infer.py --model Qwen/Qwen3-VL-2B-Instruct --kind multi
python experiments/llm/infer.py --model Qwen/Qwen3-0.6B --kind uni --task locate
```

`llm/` gives the model the values only, `mllm/` also attaches the images (`--images line_plot` to pick some), and `--task locate` asks for the indices of the anomalous points.

### Fine-tune with LoRA

```bash
python experiments/llm/finetune.py --model Qwen/Qwen3-0.6B --kind uni
python experiments/mllm/finetune.py --model Qwen/Qwen3-VL-2B-Instruct --kind uni
```

Training ends with a test run; the same command resumes an interrupted run.

### Baselines and the grounded model

```bash
python experiments/baselines/rocket.py --kind uni
python experiments/baselines/detectors.py --method iforest --kind uni

hf download day3/TSAR-1M --repo-type dataset --local-dir tsar1m
python experiments/grounded/line_geometry.py --data tsar1m --out geometry
python experiments/grounded/train.py --model Qwen/Qwen3.5-0.8B --kind uni --data tsar1m --geometry geometry --out runs/grounded_uni
```

`detectors.py` also takes `--method zscore` and `--method discord`. The grounded model marks the anomalous points with `[LOC]` tokens decoded into time steps.

## 🏗️ Build TSAR-1M from Scratch

The raw sources are not redistributed here. Get each from its original release and put it under `data/Uni/<source>/` (rows of `value,label`) or `data/Multi/<source>/` (one column per channel and a label column); `--list` prints the source names and `--inspect` shows how a source is read.

```bash
bash dataset/preprocess/preprocess_all.sh

cp .env.example .env
python dataset/labeling/label_uni.py --data_name GAIA
python dataset/labeling/label_multi.py --data_name TAO
python dataset/labeling/fix_with_llm.py TSAR-1M-claude-haiku-5-5/uni/GAIA_all_label_by_claude-haiku-5-5.json

python dataset/drawing/render_figures.py --all --split all --figure-root TSAR-1M-claude-haiku-5-5
python dataset/drawing/render_period_fold.py --all --split all --figure-root TSAR-1M-claude-haiku-5-5
python dataset/drawing/render_fusion.py --all --split all --figure-root TSAR-1M-claude-haiku-5-5
python dataset/drawing/render_signature.py --all --split all --figure-root TSAR-1M-claude-haiku-5-5
python dataset/drawing/link_figures.py TSAR-1M-claude-haiku-5-5
```

1. **Windows.** Each series is cut in time into train / validation / test regions with a gap between them, then into windows of 16 to 128 steps with at most 80% anomalous points.
2. **Labels.** Claude Haiku 5.5 labels every anomalous window given its anomalous indices (put `CLAUDE_API_KEY` in `.env`); normal windows get a fixed template. Any OpenAI-compatible endpoint also works: add `<NAME>_API_KEY` and `<NAME>_API_BASE` to `.env` and pass `--provider <NAME> --model_name <model>`.
3. **Checks.** `fix_with_llm.py` checks every record and lets the model rewrite the ones that fail (`--dry_run` only lists them).
4. **Images.** The drawing scripts render the windows, and `link_figures.py` adds the image paths to the label files.

## 📁 Repository Structure

```
├── prompts/              categories, labeling prompt, evaluation prompts
├── dataset/
│   ├── preprocess/       raw sources -> windows, split by time
│   ├── labeling/         LLM labels, checks and rewrites
│   ├── drawing/          line plot, period fold, fusion, signature matrix
│   └── model/            API client (Claude or OpenAI-compatible)
├── experiments/
│   ├── evaluation/       data loading, vLLM inference, LoRA training, metrics, analyses
│   ├── llm/              values only
│   ├── mllm/             values and images
│   ├── baselines/        ROCKET and point detectors
│   └── grounded/         grounded model with [LOC] tokens
└── assets/               figures of this README
```

## 📝 Citation

The paper is coming soon on arXiv; its BibTeX entry will be added here.

## 📄 License

The code is released under the [MIT License](LICENSE). The windows of TSAR-1M come from public datasets, each under its own license; check the license of a source before use.

## 🙏 Acknowledgements

TSAR-1M is built on 47 public time series datasets; we thank their authors for releasing them.
