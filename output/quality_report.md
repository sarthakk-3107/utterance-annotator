# Utterance Annotation Quality Report
**Generated:** 2026-04-15 00:58:39

---

## Overview
| Metric | Value |
|--------|-------|
| Total Annotations | 180 |
| Unique Utterances | 59 |
| Annotator Passes | 3 |
| Avg Confidence | 0.768 |
| Low Confidence (<0.7) | 53 |
| Ambiguity Rate | 33.89% |
| Disagreement Rate | 40.68% |

## Intent Distribution
| Intent | Count |
|--------|-------|
| general_knowledge | 48 |
| smart_home | 35 |
| music | 32 |
| shopping | 22 |
| timer_alarm | 21 |
| weather | 20 |

## Sentiment Distribution
| Sentiment | Count |
|-----------|-------|
| neutral | 78 |
| casual | 50 |
| polite | 39 |
| urgent | 11 |
| frustrated | 2 |

## Inter-Annotator Agreement (IAA)
- **Primary Intent A1 Vs A2 Agreement:** 0.644
- **Primary Intent A1 Vs A2 Kappa:** 0.565
- **Primary Intent A1 Vs A3 Agreement:** 0.915
- **Primary Intent A1 Vs A3 Kappa:** 0.896
- **Primary Intent A2 Vs A3 Agreement:** 0.61
- **Primary Intent A2 Vs A3 Kappa:** 0.525
- **Primary Intent Avg Agreement:** 0.723
- **Primary Intent Avg Kappa:** 0.662
- **Primary Intent Kappa Interpretation:** Substantial
- **Sentiment A1 Vs A2 Agreement:** 0.254
- **Sentiment A1 Vs A2 Kappa:** 0.085
- **Sentiment A1 Vs A3 Agreement:** 0.271
- **Sentiment A1 Vs A3 Kappa:** 0.086
- **Sentiment A2 Vs A3 Agreement:** 0.407
- **Sentiment A2 Vs A3 Kappa:** 0.264
- **Sentiment Avg Agreement:** 0.311
- **Sentiment Avg Kappa:** 0.145
- **Sentiment Kappa Interpretation:** Slight

## Domain-Level Quality
| Domain | Annotations | Avg Confidence | Ambiguity Rate |
|--------|-------------|----------------|----------------|
| smart_home | 30 | 0.805 | 30.0% |
| music | 30 | 0.506 | 53.33% |
| timer_alarm | 30 | 0.841 | 30.0% |
| weather | 30 | 0.836 | 26.67% |
| shopping | 30 | 0.807 | 33.33% |
| general_knowledge | 30 | 0.813 | 30.0% |

## Error Trends & Flagged Annotations
**Total Intent Disagreements:** 24

### Sample Disagreements

**Utterance:** "set the thermostat to 72"
- Conflicting intents: smart_home, shopping
- Severity: medium

**Utterance:** "hey, can you turn it down a bit?"
- Conflicting intents: smart_home, music
- Severity: medium

**Utterance:** "play some rain sounds"
- Conflicting intents: music, shopping
- Severity: medium

**Utterance:** "start the vacuum and also check my grocery list"
- Conflicting intents: smart_home, shopping
- Severity: medium

**Utterance:** "what's the weather tomorrow?"
- Conflicting intents: weather, general_knowledge
- Severity: medium

**Utterance:** "l"
- Conflicting intents: general_knowledge, music
- Severity: medium

**Utterance:** "y"
- Conflicting intents: general_knowledge, shopping
- Severity: medium

**Utterance:** " "
- Conflicting intents: general_knowledge, smart_home
- Severity: medium

**Utterance:** "s"
- Conflicting intents: general_knowledge, smart_home
- Severity: medium

**Utterance:** "o"
- Conflicting intents: general_knowledge, shopping
- Severity: medium

## Recommendations
1. **High-disagreement utterances** should be reviewed and annotation guidelines clarified
2. **Low-confidence annotations** need secondary review before training data inclusion
3. **Ambiguous utterances** may need multi-intent labeling support in the schema
4. **Domain-specific guidelines** should be created for domains with lower agreement scores
5. **Regular calibration sessions** between annotators to align on edge cases
