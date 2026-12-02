---
pretty_name: GDVBench
language:
- en
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.csv
  - split: validation
    path: data/validation.csv
  - split: test
    path: data/test.csv
---

# GDVBench

GDVBench evaluates agentic experimental-evidence extraction for ClinGen
gene-disease validity curation. Given an SOP version, gene, disease, mode of
inheritance, and one PubMed-indexed open-access paper, an agent searches and
inspects the paper and returns structured experimental-evidence entries.

For the training, validation, and test splits, see the
[GDVBench dataset on Hugging Face](https://huggingface.co/datasets/capybaraczh/GDVBench).

## Split statistics

An input is a unique `Gene`–`Disease`–`MOI`–`Reference_PMID` tuple. One input
can have multiple ground-truth evidence rows.

| Split | Evidence rows | Inputs | Papers | Genes | Diseases |
|---|---:|---:|---:|---:|---:|
| Train | 144 | 100 | 92 | 89 | 73 |
| Validation | 143 | 100 | 100 | 98 | 75 |
| Test | 276 | 200 | 199 | 183 | 139 |

The training split uses the first 100 input keys from the original training
split. Validation and test inputs were sampled with category quotas and random
seed 42. All evidence rows for an input stay in the same split.

## Files

```text
data/train.csv
data/validation.csv
data/test.csv
sop/SOP9.md
sop/SOP10.md
sop/SOP11.md
```

## Data fields

- `Gene`, `GENE ID`: target gene and identifier.
- `Disease`, `DISEASE ID`: target disease and identifier.
- `MOI`: mode of inheritance.
- `Reference_PMID`: PubMed identifier for the source paper.
- `SOP`: ClinGen SOP version used for curation.
- `Label`: curator evidence-entry label.
- `Experimental_Category`: experimental-evidence category.
- `Explanation`: curator evidence explanation.
- `Points`, `Default_Points`, `Reason_Changed`, `Score_Status`: scoring
  annotation and adjustment information.
- `UUID`: source-record identifier.
- `Pubmed OA`: open-access filter flag at dataset construction time.

## Construction summary

The source annotations come from expert-curated ClinGen gene-disease validity
records. The benchmark retains scored experimental evidence linked to
open-access PubMed papers and removes entries whose evidence depends on multiple
papers. LLM-assisted filtering selects annotations whose essential claim can be
verified from the paper supplied to the agent.

## Documents

See the GDVBench dataset card for document availability and setup. Eligible
articles can be obtained from [PMC Open Access services](https://pmc.ncbi.nlm.nih.gov/tools/oa-service/)
or the publisher under the article's terms. The original runs used MinerU 2.7.3
with the hybrid backend for text extraction and 200 dpi JPEGs for page
inspection. The harness expects this layout:

```text
documents/
├── content/<PMID>/hybrid_auto/<PMID>_content_list.json
├── content/<PMID>/hybrid_auto/<PMID>.md
└── img/<PMID>/*.jpg
```

The PMC
[ID Converter API](https://pmc.ncbi.nlm.nih.gov/tools/id-converter-api/) can
map a PMID to a PMCID. The PMC OA service reports available resources and the
article-level license; consumers remain responsible for complying with those
terms.

## Evaluation

Evidence categories are normalized by merging ClinGen scoring subtypes that
represent the same evidence class. A predicted category is matched exactly to
at most one ground-truth entry.

The primary metric is mean per-input Jaccard:

```text
Jaccard = TP / (TP + FP + FN)
```

Category precision and recall are also reported. Point metrics are computed on
category-matched pairs:

- normalized MAE for assigned points;
- trend accuracy for increased, decreased, or unchanged points relative to the
  default.
