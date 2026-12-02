# Local document artifacts

The RACE checkout stores the local document cache here. See the GDVBench
dataset card for document availability and setup.

For each PMID, place the MinerU 2.7.3 hybrid outputs and the 200 dpi page
images at these paths:

```text
content/<PMID>/hybrid_auto/<PMID>_content_list.json
content/<PMID>/hybrid_auto/<PMID>.md
img/<PMID>/*.jpg
```

The RACE agent uses `content_list.json` for keyword search and the page images
for VLM-assisted page inspection. The Markdown file supports text-mode
evaluation.

Only download and process papers whose terms permit your intended use. Keep
article-license metadata with your local document cache.
