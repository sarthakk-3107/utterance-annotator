# Alexa-Style Utterance Annotator & Quality Pipeline

An end-to-end NLU data annotation pipeline that generates synthetic voice assistant utterances, runs multi-annotator labeling (intent, entities, slots, sentiment), and produces inter-annotator agreement metrics with error trend analysis.

Built to demonstrate proficiency in **text annotation, linguistic data processing, data quality analysis, and NLU pipeline design** — core skills for ML Data Linguist roles.

## What It Does

1. **Generates** synthetic voice assistant utterances across 6 domains (smart home, music, timers, weather, shopping, general knowledge) via OpenAI
2. **Annotates** each utterance with intent classification, named entity recognition, slot filling, and sentiment — simulating 3 independent annotators with varying confidence levels
3. **Computes** inter-annotator agreement (Cohen's Kappa + percentage agreement) across annotator pairs
4. **Identifies** error trends: intent disagreements, low-confidence labels, ambiguous utterances
5. **Generates** a quality report (Markdown) and interactive dashboard (Streamlit)

## Setup

```bash
pip install openai pandas streamlit plotly
export OPENAI_API_KEY="sk-..."
```

## Usage

```bash
# Run the full pipeline
python pipeline.py

# Launch the dashboard
streamlit run dashboard.py
```

## Configuration

Edit the top of `pipeline.py` to adjust:

- `NUM_UTTERANCES` — total utterances to generate (default: 60)
- `NUM_ANNOTATOR_PASSES` — simulated annotators (default: 3)
- `OPENAI_MODEL` — model to use (default: gpt-4o-mini)

## Output Files

```
output/
├── utterances.json        # Raw generated utterances
├── annotations.json       # All annotation results (JSON)
├── annotations.csv        # Same data in CSV for Excel analysis
├── quality_analysis.json  # Computed quality metrics
└── quality_report.md      # Human-readable quality report
```

## Key Metrics

- **Cohen's Kappa** — measures agreement beyond chance between annotator pairs
- **Ambiguity Rate** — % of utterances flagged as ambiguous
- **Disagreement Rate** — % of utterances where annotators assigned different intents
- **Confidence Distribution** — per-annotation confidence scores across domains

## Tech Stack

Python, OpenAI API, pandas, Streamlit, Plotly

## Cost Estimate

With `gpt-4o-mini` at default settings (60 utterances × 3 passes):
~$0.30–0.50 per full pipeline run.
