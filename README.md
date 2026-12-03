# RACE

[![GDVBench dataset on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/capybaraczh/GDVBench)

RACE is a context-optimization method for tool-using agents. It learns and
updates a compact playbook from tree-structured rollouts, trajectory
reflection, and rule curation while keeping the agent model frozen.

This repository contains code only. Benchmark data, paper documents, retrieval
corpora, and retrosynthesis assets must be downloaded separately and placed as
described below.

## Code structure

```text
RACE/
├── race/
│   ├── train.py                # training entry point
│   ├── test.py                 # SearchQA and retrosynthesis evaluation
│   ├── benchmark.py            # GDVBench evaluation
│   ├── branching.py            # tree-structured rollout generation
│   ├── reflector.py            # trajectory reflection
│   ├── curator.py              # playbook rule editing
│   ├── rule_store.py           # rule statistics and sampling
│   ├── agent/                  # GDVBench and SearchQA agents
│   ├── retro_r1/               # Retro-R1 adapter
│   └── prompt/                 # task prompts
├── configs/                    # training and evaluation launchers
├── scripts/                    # data download and validation utilities
├── GDVbench/                   # local GDVBench data and documents
├── data/                       # local third-party benchmark data
└── results/                    # local outputs
```

## Installation

```bash
git clone https://github.com/ChenZihao0121/RACE.git
cd RACE

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Configure the API key required by the selected model:

```bash
export DEEPSEEK_API_KEY="..."
# or OPENAI_API_KEY / DASHSCOPE_API_KEY
```

The launchers use `deepseek-v3.2` by default. Override the model when needed:

```bash
export MODEL_NAME=<MODEL_NAME>
export VLM_MODEL_NAME=<VLM_MODEL_NAME>
```

### Optional W&B monitoring

Training can report running pre/post scores, playbook size, validation metrics,
retry statistics, and the final playbook artifact to Weights & Biases. Install
the optional dependency and authenticate:

```bash
python -m pip install -e ".[monitoring]"
wandb login
```

Enable monitoring for any training launcher by setting a project name:

```bash
export WANDB_PROJECT=<WANDB_PROJECT>
export WANDB_RUN_NAME=<OPTIONAL_RUN_NAME>
```

If `WANDB_PROJECT` is not set, W&B monitoring is disabled.

## Data placement

The complete local data layout is:

```text
RACE/
├── GDVbench/
│   ├── data/
│   │   ├── train.csv
│   │   ├── validation.csv
│   │   └── test.csv
│   ├── sop/
│   │   ├── SOP9.md
│   │   ├── SOP10.md
│   │   └── SOP11.md
│   └── documents/
│       ├── content/<PMID>/hybrid_auto/<PMID>_content_list.json
│       ├── content/<PMID>/hybrid_auto/<PMID>.md
│       └── img/<PMID>/*.jpg
└── data/
    ├── papersearchqa/
    │   ├── train.json
    │   ├── validation.json
    │   └── test.json
    └── retro/
        ├── train.jsonl
        ├── validation.jsonl
        ├── test.jsonl
        └── chembl_test.jsonl
```

### GDVBench

The public release of GDVBench is pending. Once available, run these commands
to download the annotations and SOP files:

```bash
python -m pip install -e ".[huggingface]"

python scripts/download_gdvbench.py \
  --repo-id capybaraczh/GDVBench \
  --output GDVbench
```

For the paper documents, follow the setup instructions in the GDVBench dataset
card. The original runs used MinerU 2.7.3 with the hybrid backend for text
extraction and 200 dpi JPEGs for page inspection.

Documents may also be stored outside the repository:

```bash
export CONTENT_BASE_DIR=/absolute/path/to/content
export IMG_DIR=/absolute/path/to/img
```

### PaperSearchQA / SearchQA

Download the dataset and PubMed retrieval corpus from the original project:

- [PaperSearchQA code](https://github.com/jmhb0/PaperSearchQA)
- [PaperSearchQA datasets](https://huggingface.co/collections/jmhb/papersearchqa)
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)

Place the prepared train, validation, and test files under
`data/papersearchqa/`, or point the launchers to files elsewhere:

```bash
export SEARCHQA_TRAIN_DATA=/absolute/path/to/train.json
export SEARCHQA_VAL_DATA=/absolute/path/to/validation.json
export SEARCHQA_TEST_DATA=/absolute/path/to/test.json
```

RACE accepts PaperSearchQA files in `.json`, `.jsonl`, or `.parquet` format.

### Retro* / ChEMBL-1000

Follow the original repositories to install the environment and download the
data, single-step model, starting molecules, templates, and ChEMBL-1000 test
set:

- [Retro-R1 setup](https://github.com/GenSI-THUAIR/Retro-R1)
- [Retro*](https://github.com/binghong-ml/retro_star)

Configure the upstream environment and prepared split files:

```bash
export RETRO_R1_ROOT=/absolute/path/to/Retro-R1
export RETRO_R1_DATA_ROOT=/absolute/path/to/retro_data
export RETRO_TRAIN_DATA=/absolute/path/to/train.jsonl
export RETRO_VAL_DATA=/absolute/path/to/validation.jsonl
export RETRO_TEST_DATA=/absolute/path/to/test.jsonl
```

Each prepared JSONL record must include `question`, `target`, and
`target_molecule`.

## Training

### GDVBench

```bash
bash configs/train_gdvbench.sh
```

Default output:

```text
results/gdvbench/
```

### PaperSearchQA

Start the PaperSearchQA/Search-R1 retrieval service:

```bash
SEARCH_R1_ROOT=/absolute/path/to/PaperSearchQA/search-r1 \
  bash scripts/start_searchqa_retriever.sh all
```

Then start training:

```bash
bash configs/train_searchqa.sh
```

Default output:

```text
results/searchqa/
```

### Retro*

```bash
bash configs/train_retro.sh
```

Default output:

```text
results/retro/
```

## Evaluation

Each training command creates a timestamped `<run>` directory under its default
output directory. Set `PLAYBOOK_PATH` to the `final_playbook.md` in that
directory before evaluation.

### GDVBench test set

```bash
PLAYBOOK_PATH=results/gdvbench/<run>/final_playbook.md \
  bash configs/evaluate_gdvbench.sh
```

Default result file:

```text
results/gdvbench_test.json
```

### PaperSearchQA test set

Keep the retrieval service running, then execute:

```bash
PLAYBOOK_PATH=results/searchqa/<run>/final_playbook.md \
  bash configs/evaluate_searchqa.sh
```

Default output:

```text
results/searchqa_test/
```

### Retro* test set

```bash
PLAYBOOK_PATH=results/retro/<run>/final_playbook.md \
  bash configs/evaluate_retro.sh
```

### ChEMBL-1000 test set

Use the ChEMBL-1000 file downloaded and prepared through Retro-R1:

```bash
RETRO_TEST_DATA=/absolute/path/to/chembl_test.jsonl \
PLAYBOOK_PATH=results/retro/<run>/final_playbook.md \
  bash configs/evaluate_retro.sh
```

## Citation

```bibtex
@misc{chen2026raceruleevolvingagenticcontext,
  title={RACE: Rule-evolving Agentic Context Engineering},
  author={Zihao Chen and Xiangyue Zhao and Peilin Zhao},
  year={2026},
  eprint={2612.03366},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2612.03366},
}
```
