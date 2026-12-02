# Local external benchmark data

Download the datasets from the original benchmark owners and place the files
under `papersearchqa/` and `retro/`.

Expected local paths:

```text
data/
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

The filenames are defaults only. You can keep all external data outside this
repository and set `SEARCHQA_*_DATA` or `RETRO_*_DATA` to absolute paths.

Authoritative sources:

- [PaperSearchQA code](https://github.com/jmhb0/PaperSearchQA)
- [PaperSearchQA Hugging Face collection](https://huggingface.co/collections/jmhb/papersearchqa)
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)
- [Retro-R1 setup and ChEMBL-1000 link](https://github.com/GenSI-THUAIR/Retro-R1#download-the-necessary-files)
- [Retro*](https://github.com/binghong-ml/retro_star)

Do not commit or redistribute these files from RACE unless you have obtained
separate permission from the applicable rights holder.
