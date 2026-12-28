# CampusPilot AI — Private, On-Device University Intelligence Assistant

CampusPilot AI is a prototype for question answering over university documents using a small open-source language model that runs locally. The design combines PDF page extraction, local retrieval, source-grounded answers and an evaluation workflow.

> **Project status:** Initial code and evaluation framework are committed. The complete runtime has not yet been benchmarked end-to-end in this repository. Do not interpret the included test set or university scores as verified results. Add the selected public source PDF, run the model and evaluation, inspect errors, and replace the provisional university evidence ratings before presenting measured outcomes.

## Assignment objectives

- Run an open-source model with fewer than 4B parameters locally; no paid API or cloud inference.
- Answer questions from a public document of at least 40 pages with page-level references.
- Abstain when the document does not support an answer.
- Evaluate 25 questions: 10 easy, 10 challenging and 5 unanswerable.
- Record accuracy, latency, memory use and unsupported-answer behaviour.
- Compare a baseline configuration with one changed retrieval variable.
- Score 25 private Indian universities using a transparent weighted framework.

## Architecture

1. Extract PDF text while preserving page numbers.
2. Split source text into chunks and retrieve relevant passages locally with TF-IDF.
3. Pass retrieved context to a local GGUF instruct model through llama.cpp.
4. Return an answer with page references, or abstain when evidence is insufficient.
5. Run the evaluation script and save per-question outputs and runtime measurements.

## Model and runtime

The starter configuration targets **Qwen2.5-1.5B-Instruct** in GGUF format through `llama-cpp-python`. The model file is not committed: download it locally using the helper script. Check the model artifact and licence before redistribution.

## Repository structure

- `app/`: Streamlit interface, configuration, local model download, RAG core and evaluation runner.
- `docs/`: source document provenance checklist.
- `evaluation/`: 25-question template, university scoring data and methodology.
- `pitch/`: demo and interview scripts plus one-page note.

## Setup

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app/download_model.py
```

Place the selected public 40+ page PDF at `docs/source.pdf`. Record its title, issuing organisation, publication date, stable URL and page count in `docs/source_record.md`. Then launch:

```bash
streamlit run app/assistant.py
```

Run evaluation after tailoring all question prompts and answer keys to the selected source:

```bash
python app/evaluate.py
python evaluation/score_universities.py
```

## Evaluation protocol

The provided question sheet is a **template**. Review and adapt every expected answer against the chosen PDF. Report measured results only after running the app locally. Record hardware, operating system, model file and quantization, context length, retrieval chunk size, thread count, warm/cold latency methodology and memory measurement method. Compare baseline and changed-variable settings on the same questions and hardware.

The script's keyword-based answer check is a screening proxy, not a substitute for human adjudication. Do not claim accuracy, latency, memory or hallucination rates until the measurements exist.

## University scoring

The spreadsheet contains an initial 25-university screening framework. Its ratings are hypotheses for prioritisation, not a completed evidence audit. Verify each institution's current official evidence, cite URLs and access dates, and revise ratings consistently before making claims. See `evaluation/university_methodology.md`.

## Responsible use and limitations

- This is a document-navigation prototype, not an official admissions or counselling service.
- Check answers against cited pages.
- Do not upload private or copyrighted material without permission.
- The model can still produce incorrect statements; abstention and citations reduce but do not eliminate this risk.
- Do not present evaluation as independently validated until the full protocol is executed and reviewed.

## Demo

Add the recorded product demo URL here after recording: **TODO**.

## Author

GitHub: https://github.com/vanshikadalal1609
