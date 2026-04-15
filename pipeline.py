"""
Alexa-Style Utterance Annotator & Quality Pipeline
====================================================
Generates synthetic voice assistant utterances, annotates them with
intent/entities/slots/sentiment via OpenAI, and runs annotation
quality analysis with inter-annotator agreement metrics.

Usage:
    pip install openai pandas
    export OPENAI_API_KEY="sk-..."
    python pipeline.py
"""

import os
import json
import time
import random
import hashlib
from datetime import datetime
from collections import Counter

import openai
import pandas as pd

# ──────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────

OPENAI_MODEL = "gpt-4o-mini"  # cost-effective for annotation tasks
NUM_UTTERANCES = 60  # total synthetic utterances to generate
NUM_ANNOTATOR_PASSES = 3  # simulate multiple annotators for IAA
OUTPUT_DIR = "output"

INTENT_DOMAINS = {
    "smart_home": [
        "turn on/off lights", "set thermostat", "lock doors",
        "start robot vacuum", "control smart plugs"
    ],
    "music": [
        "play a song", "play genre", "play artist",
        "skip track", "set volume"
    ],
    "timer_alarm": [
        "set timer", "set alarm", "cancel timer",
        "snooze alarm", "check remaining time"
    ],
    "weather": [
        "current weather", "weekly forecast", "rain check",
        "temperature query", "weather comparison"
    ],
    "shopping": [
        "add to cart", "reorder item", "check order status",
        "find deals", "compare prices"
    ],
    "general_knowledge": [
        "factual question", "definition query", "how-to question",
        "calculation", "conversion"
    ],
}

ENTITY_TYPES = [
    "DEVICE", "LOCATION", "TIME", "DURATION", "ARTIST", "SONG",
    "GENRE", "TEMPERATURE", "NUMBER", "ITEM", "CITY", "DATE",
    "PERSON", "UNIT", "ACTION"
]

SENTIMENT_LABELS = ["neutral", "polite", "urgent", "frustrated", "casual"]

client = openai.OpenAI()


# ──────────────────────────────────────────────────────────────────
# STEP 1: GENERATE SYNTHETIC UTTERANCES
# ──────────────────────────────────────────────────────────────────

def generate_utterances(num_per_domain: int = 10) -> list[dict]:
    """Generate synthetic voice assistant utterances via OpenAI."""
    all_utterances = []

    for domain, examples in INTENT_DOMAINS.items():
        print(f"  Generating utterances for domain: {domain}")

        prompt = f"""Generate exactly {num_per_domain} realistic voice assistant utterances 
for the "{domain}" domain. These should sound like real things people say to Alexa/Siri/Google.

Example sub-intents: {', '.join(examples)}

CRITICAL — at least 40% of utterances MUST be deliberately tricky:
- Cross-domain ambiguity: "play rain sounds" (music or weather?), "turn it up" (volume or thermostat?), "set it to 72" (timer or thermostat?), "check my list" (shopping or timer?)
- Incomplete/vague: "do that thing again", "the usual", "same as yesterday", "never mind wait actually..."
- Multi-intent: "turn off the lights and play some chill music and what's the weather tomorrow"
- Slang/casual: "yo bump that track", "kill the lights fam", "what's it looking like out there"
- Implicit intent: "I'm cold" (set thermostat?), "I'm bored" (play music?), "it's too loud" (volume?)
- Corrections mid-sentence: "play jazz no wait play lo-fi beats"
- With typos or speech recognition errors: "set a tamer for five minutes", "play be Beatles"

The remaining can be straightforward utterances.

Return ONLY a JSON array of strings, no other text:
["utterance1", "utterance2", ...]"""

        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9,
            response_format={"type": "json_object"},
        )

        try:
            content = response.choices[0].message.content
            parsed = json.loads(content)
            # handle both {"utterances": [...]} and direct [...]
            utts = parsed if isinstance(parsed, list) else list(parsed.values())[0]
            for u in utts[:num_per_domain]:
                all_utterances.append({
                    "id": hashlib.md5(u.encode()).hexdigest()[:8],
                    "utterance": u,
                    "source_domain": domain,
                    "generated_at": datetime.now().isoformat(),
                })
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            print(f"    ⚠ Parse error for {domain}: {e}")

        time.sleep(0.5)  # rate limit courtesy

    print(f"  ✓ Generated {len(all_utterances)} total utterances\n")
    return all_utterances


# ──────────────────────────────────────────────────────────────────
# STEP 2: ANNOTATE UTTERANCES (SIMULATED MULTI-ANNOTATOR)
# ──────────────────────────────────────────────────────────────────

def annotate_utterance(utterance: str, annotator_id: int) -> dict:
    """Annotate a single utterance with intent, entities, slots, sentiment."""

    # Each annotator has a distinct persona with different biases
    # This is the key to realistic disagreement
    annotator_personas = {
        1: {
            "temp": 0.3,
            "persona": """You are a STRICT senior annotator. You follow guidelines literally.
- You almost never mark things as ambiguous — you pick the single best intent.
- You tend to label sentiment as "neutral" unless there's very strong evidence otherwise.
- For vague utterances, you default to the most common/literal interpretation.
- You mark low confidence only when genuinely unsure.
- You are conservative with entity extraction — only tag clear, explicit entities."""
        },
        2: {
            "temp": 0.9,
            "persona": """You are a LIBERAL junior annotator, fairly new to the job.
- You frequently see ambiguity and mark is_ambiguous=true often (~40% of the time).
- You tend to read sentiment into utterances — casual speech feels "casual", short commands feel "urgent".
- For cross-domain utterances, you sometimes pick the less obvious secondary domain as primary.
- Your confidence tends to be lower (0.5-0.8 range).
- You're generous with entity extraction — you tag implicit entities too."""
        },
        3: {
            "temp": 0.7,
            "persona": """You are a PRAGMATIC mid-level annotator who focuses on user intent.
- You care about what the user WANTS, not what they literally said.
- "I'm cold" → smart_home (they want the thermostat adjusted), not general_knowledge.
- You treat multi-intent utterances by picking the FIRST intent mentioned as primary.
- You flag ambiguity only for genuinely confusing cases (~20% of the time).
- You sometimes disagree with obvious categorizations when pragmatic interpretation differs.
- Your sentiment labels lean toward "polite" or "casual" for most utterances."""
        },
    }

    persona = annotator_personas.get(annotator_id, annotator_personas[1])

    prompt = f"""{persona['persona']}

Annotate this voice assistant utterance:

Utterance: "{utterance}"

Available intents: {list(INTENT_DOMAINS.keys())}
Available entity types: {ENTITY_TYPES}
Available sentiments: {SENTIMENT_LABELS}

Return ONLY valid JSON:
{{
    "primary_intent": "one of the available intents",
    "secondary_intent": "another intent or null if none",
    "entities": [
        {{"text": "extracted span", "type": "ENTITY_TYPE", "start": 0, "end": 5}}
    ],
    "slots": {{
        "slot_name": "slot_value"
    }},
    "sentiment": "one of the available sentiments",
    "is_ambiguous": true/false,
    "ambiguity_reason": "explanation if ambiguous, else null",
    "confidence": 0.0 to 1.0
}}"""

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=persona["temp"],
        response_format={"type": "json_object"},
    )

    try:
        result = json.loads(response.choices[0].message.content)

        # Post-processing: inject realistic noise for annotator 2 (junior)
        # ~30% chance of flipping to a random related intent (simulates human error)
        if annotator_id == 2 and random.random() < 0.30:
            intents = list(INTENT_DOMAINS.keys())
            current = result.get("primary_intent", "")
            other_intents = [i for i in intents if i != current]
            if other_intents:
                result["primary_intent"] = random.choice(other_intents)
                result["confidence"] = round(random.uniform(0.3, 0.55), 2)

        # Annotator 3 sometimes swaps primary/secondary
        if annotator_id == 3 and result.get("secondary_intent") and random.random() < 0.35:
            result["primary_intent"], result["secondary_intent"] = (
                result["secondary_intent"], result["primary_intent"]
            )
            result["confidence"] = round(min(result.get("confidence", 0.7), 0.65), 2)

        # Annotator 2 also randomizes sentiment more aggressively
        if annotator_id == 2 and random.random() < 0.25:
            result["sentiment"] = random.choice(["urgent", "frustrated", "casual"])

        return result
    except json.JSONDecodeError:
        return {"error": "parse_failure", "raw": response.choices[0].message.content}


def annotate_all(utterances: list[dict], num_passes: int = 3) -> list[dict]:
    """Run multiple annotation passes over all utterances."""
    annotations = []
    total = len(utterances) * num_passes
    count = 0

    for utt in utterances:
        for annotator_id in range(1, num_passes + 1):
            count += 1
            if count % 10 == 0:
                print(f"  Annotating... {count}/{total}")

            annotation = annotate_utterance(utt["utterance"], annotator_id)
            annotations.append({
                "utterance_id": utt["id"],
                "utterance": utt["utterance"],
                "source_domain": utt["source_domain"],
                "annotator_id": annotator_id,
                **annotation,
            })
            time.sleep(0.3)

    print(f"  ✓ Completed {len(annotations)} annotations\n")
    return annotations


# ──────────────────────────────────────────────────────────────────
# STEP 3: QUALITY ANALYSIS & INTER-ANNOTATOR AGREEMENT
# ──────────────────────────────────────────────────────────────────

def compute_pairwise_agreement(labels_a: list, labels_b: list) -> float:
    """Simple percentage agreement between two annotator label sets."""
    if len(labels_a) != len(labels_b) or len(labels_a) == 0:
        return 0.0
    matches = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    return matches / len(labels_a)


def compute_cohens_kappa(labels_a: list, labels_b: list) -> float:
    """Cohen's Kappa for inter-annotator agreement."""
    n = len(labels_a)
    if n == 0:
        return 0.0

    all_labels = sorted(set(labels_a) | set(labels_b))
    observed_agreement = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    # expected agreement by chance
    expected = 0.0
    for label in all_labels:
        p_a = labels_a.count(label) / n
        p_b = labels_b.count(label) / n
        expected += p_a * p_b

    if expected == 1.0:
        return 1.0
    return (observed_agreement - expected) / (1.0 - expected)


def kappa_interpretation(kappa: float) -> str:
    """Interpret Cohen's Kappa score."""
    if kappa < 0:
        return "Poor"
    elif kappa < 0.20:
        return "Slight"
    elif kappa < 0.40:
        return "Fair"
    elif kappa < 0.60:
        return "Moderate"
    elif kappa < 0.80:
        return "Substantial"
    else:
        return "Almost Perfect"


def run_quality_analysis(annotations: list[dict]) -> dict:
    """Comprehensive quality analysis on annotation results."""
    df = pd.DataFrame(annotations)
    df_valid = df[~df.get("error", pd.Series([None] * len(df))).notna() | (df.get("error", pd.Series([None] * len(df))).isna())]

    results = {
        "total_annotations": len(df),
        "unique_utterances": df["utterance_id"].nunique(),
        "annotators": sorted(df["annotator_id"].unique().tolist()),
    }

    # ── Intent Distribution ──
    if "primary_intent" in df.columns:
        intent_counts = df["primary_intent"].value_counts().to_dict()
        results["intent_distribution"] = intent_counts

    # ── Sentiment Distribution ──
    if "sentiment" in df.columns:
        sentiment_counts = df["sentiment"].value_counts().to_dict()
        results["sentiment_distribution"] = sentiment_counts

    # ── Ambiguity Rate ──
    if "is_ambiguous" in df.columns:
        ambiguous_count = df["is_ambiguous"].sum()
        results["ambiguity_rate"] = round(ambiguous_count / len(df) * 100, 2)

    # ── Average Confidence ──
    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
        results["avg_confidence"] = round(df["confidence"].mean(), 3)
        results["low_confidence_annotations"] = int((df["confidence"] < 0.7).sum())

    # ── Inter-Annotator Agreement (IAA) ──
    iaa_results = {}
    utterance_ids = df["utterance_id"].unique()

    for field in ["primary_intent", "sentiment"]:
        if field not in df.columns:
            continue

        pair_agreements = []
        pair_kappas = []
        annotator_ids = sorted(df["annotator_id"].unique())

        for i in range(len(annotator_ids)):
            for j in range(i + 1, len(annotator_ids)):
                a_id, b_id = annotator_ids[i], annotator_ids[j]
                labels_a, labels_b = [], []

                for uid in utterance_ids:
                    a_rows = df[(df["utterance_id"] == uid) & (df["annotator_id"] == a_id)]
                    b_rows = df[(df["utterance_id"] == uid) & (df["annotator_id"] == b_id)]
                    if len(a_rows) > 0 and len(b_rows) > 0:
                        labels_a.append(str(a_rows.iloc[0][field]))
                        labels_b.append(str(b_rows.iloc[0][field]))

                if labels_a:
                    agr = compute_pairwise_agreement(labels_a, labels_b)
                    kap = compute_cohens_kappa(labels_a, labels_b)
                    pair_agreements.append(agr)
                    pair_kappas.append(kap)
                    iaa_results[f"{field}_A{a_id}_vs_A{b_id}_agreement"] = round(agr, 3)
                    iaa_results[f"{field}_A{a_id}_vs_A{b_id}_kappa"] = round(kap, 3)

        if pair_agreements:
            avg_agr = sum(pair_agreements) / len(pair_agreements)
            avg_kap = sum(pair_kappas) / len(pair_kappas)
            iaa_results[f"{field}_avg_agreement"] = round(avg_agr, 3)
            iaa_results[f"{field}_avg_kappa"] = round(avg_kap, 3)
            iaa_results[f"{field}_kappa_interpretation"] = kappa_interpretation(avg_kap)

    results["inter_annotator_agreement"] = iaa_results

    # ── Error Trend Analysis ──
    error_trends = []

    # find utterances where annotators disagree on intent
    for uid in utterance_ids:
        uid_rows = df[df["utterance_id"] == uid]
        if "primary_intent" in uid_rows.columns:
            intents = uid_rows["primary_intent"].dropna().unique()
            if len(intents) > 1:
                error_trends.append({
                    "utterance_id": uid,
                    "utterance": uid_rows.iloc[0]["utterance"],
                    "conflicting_intents": intents.tolist(),
                    "issue": "intent_disagreement",
                    "severity": "high" if len(intents) > 2 else "medium",
                })

    # find low-confidence annotations
    if "confidence" in df.columns:
        low_conf = df[df["confidence"] < 0.6]
        for _, row in low_conf.iterrows():
            error_trends.append({
                "utterance_id": row["utterance_id"],
                "utterance": row["utterance"],
                "annotator": row["annotator_id"],
                "confidence": row.get("confidence"),
                "issue": "low_confidence",
                "severity": "medium",
            })

    results["error_trends"] = error_trends[:30]  # cap for readability
    results["total_disagreements"] = len(
        [e for e in error_trends if e["issue"] == "intent_disagreement"]
    )
    results["disagreement_rate"] = round(
        results["total_disagreements"] / max(len(utterance_ids), 1) * 100, 2
    )

    # ── Domain-Level Quality ──
    domain_quality = {}
    for domain in df["source_domain"].unique():
        domain_df = df[df["source_domain"] == domain]
        dq = {"count": len(domain_df)}
        if "confidence" in domain_df.columns:
            dq["avg_confidence"] = round(domain_df["confidence"].mean(), 3)
        if "is_ambiguous" in domain_df.columns:
            dq["ambiguity_rate"] = round(
                domain_df["is_ambiguous"].sum() / len(domain_df) * 100, 2
            )
        domain_quality[domain] = dq
    results["domain_quality"] = domain_quality

    return results


# ──────────────────────────────────────────────────────────────────
# STEP 4: GENERATE QUALITY REPORT
# ──────────────────────────────────────────────────────────────────

def generate_report(quality_results: dict, output_path: str):
    """Generate a markdown quality report."""
    r = quality_results
    iaa = r.get("inter_annotator_agreement", {})

    report = f"""# Utterance Annotation Quality Report
**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Overview
| Metric | Value |
|--------|-------|
| Total Annotations | {r['total_annotations']} |
| Unique Utterances | {r['unique_utterances']} |
| Annotator Passes | {len(r['annotators'])} |
| Avg Confidence | {r.get('avg_confidence', 'N/A')} |
| Low Confidence (<0.7) | {r.get('low_confidence_annotations', 'N/A')} |
| Ambiguity Rate | {r.get('ambiguity_rate', 'N/A')}% |
| Disagreement Rate | {r.get('disagreement_rate', 'N/A')}% |

## Intent Distribution
| Intent | Count |
|--------|-------|
"""
    for intent, count in sorted(
        r.get("intent_distribution", {}).items(), key=lambda x: -x[1]
    ):
        report += f"| {intent} | {count} |\n"

    report += f"""
## Sentiment Distribution
| Sentiment | Count |
|-----------|-------|
"""
    for sent, count in sorted(
        r.get("sentiment_distribution", {}).items(), key=lambda x: -x[1]
    ):
        report += f"| {sent} | {count} |\n"

    report += f"""
## Inter-Annotator Agreement (IAA)
"""
    for key, val in iaa.items():
        clean_key = key.replace("_", " ").title()
        report += f"- **{clean_key}:** {val}\n"

    report += f"""
## Domain-Level Quality
| Domain | Annotations | Avg Confidence | Ambiguity Rate |
|--------|-------------|----------------|----------------|
"""
    for domain, dq in r.get("domain_quality", {}).items():
        report += f"| {domain} | {dq['count']} | {dq.get('avg_confidence', 'N/A')} | {dq.get('ambiguity_rate', 'N/A')}% |\n"

    report += f"""
## Error Trends & Flagged Annotations
**Total Intent Disagreements:** {r.get('total_disagreements', 0)}

### Sample Disagreements
"""
    disagreements = [e for e in r.get("error_trends", []) if e["issue"] == "intent_disagreement"]
    for e in disagreements[:10]:
        report += f"""
**Utterance:** "{e['utterance']}"
- Conflicting intents: {', '.join(e['conflicting_intents'])}
- Severity: {e['severity']}
"""

    report += """
## Recommendations
1. **High-disagreement utterances** should be reviewed and annotation guidelines clarified
2. **Low-confidence annotations** need secondary review before training data inclusion
3. **Ambiguous utterances** may need multi-intent labeling support in the schema
4. **Domain-specific guidelines** should be created for domains with lower agreement scores
5. **Regular calibration sessions** between annotators to align on edge cases
"""

    with open(output_path, "w") as f:
        f.write(report)
    print(f"  ✓ Report saved to {output_path}")


# ──────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    utts_per_domain = max(NUM_UTTERANCES // len(INTENT_DOMAINS), 5)

    # Step 1: Generate
    print("=" * 60)
    print("STEP 1: Generating synthetic utterances")
    print("=" * 60)
    utterances = generate_utterances(num_per_domain=utts_per_domain)

    utts_path = os.path.join(OUTPUT_DIR, "utterances.json")
    with open(utts_path, "w") as f:
        json.dump(utterances, f, indent=2)
    print(f"  Saved to {utts_path}\n")

    # Step 2: Annotate
    print("=" * 60)
    print("STEP 2: Running multi-annotator annotation passes")
    print("=" * 60)
    annotations = annotate_all(utterances, num_passes=NUM_ANNOTATOR_PASSES)

    ann_path = os.path.join(OUTPUT_DIR, "annotations.json")
    with open(ann_path, "w") as f:
        json.dump(annotations, f, indent=2)
    print(f"  Saved to {ann_path}\n")

    # also save as CSV for Excel analysis (job desc mentions Excel)
    ann_df = pd.DataFrame(annotations)
    csv_path = os.path.join(OUTPUT_DIR, "annotations.csv")
    ann_df.to_csv(csv_path, index=False)
    print(f"  CSV saved to {csv_path}\n")

    # Step 3: Quality Analysis
    print("=" * 60)
    print("STEP 3: Running quality analysis")
    print("=" * 60)
    quality_results = run_quality_analysis(annotations)

    qa_path = os.path.join(OUTPUT_DIR, "quality_analysis.json")
    with open(qa_path, "w") as f:
        json.dump(quality_results, f, indent=2, default=str)
    print(f"  Saved to {qa_path}\n")

    # Step 4: Report
    print("=" * 60)
    print("STEP 4: Generating quality report")
    print("=" * 60)
    report_path = os.path.join(OUTPUT_DIR, "quality_report.md")
    generate_report(quality_results, report_path)

    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Utterances generated: {len(utterances)}")
    print(f"  Annotations created:  {len(annotations)}")
    print(f"  Disagreement rate:    {quality_results.get('disagreement_rate', 'N/A')}%")
    iaa = quality_results.get("inter_annotator_agreement", {})
    kappa = iaa.get("primary_intent_avg_kappa", "N/A")
    interp = iaa.get("primary_intent_kappa_interpretation", "")
    print(f"  Intent IAA (Kappa):   {kappa} ({interp})")
    print(f"\n  Outputs in ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
