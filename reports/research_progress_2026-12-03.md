# Historical Trust Baseline — Research Progress

Date: 3 December 2026

## 1. RAG email analysis prototype

The local prototype combines:
- Semantic retrieval using BAAI/bge-small-en-v1.5.
- ChromaDB historical email storage.
- Structured sender-recipient relationship evidence.
- Deterministic textual risk indicators.
- Qwen2.5 7B through local Ollama inference.

The current proof-of-concept collection contains 1,000 sampled canonical Enron events. This is a pipeline smoke-test collection, not a representative evaluation corpus.

## 2. Controlled ablation experiment

Four configurations were compared:

| Configuration | Semantic RAG | Relationship evidence | Risk indicators |
|---|---|---|---|
| A | Yes | No | No |
| B | Yes | Yes | No |
| C | Yes | No | Yes |
| D | Yes | Yes | Yes |

The same retrieved semantic evidence was reused across configurations for each email. The system prompt and model settings were held constant.

### Initial synthetic test

Two synthetic messages were evaluated: a benign gas-contract document request and a malicious payment-change request.

| Configuration | Benign | Malicious |
|---|---|---|
| A | BENIGN | SUSPICIOUS |
| B | BENIGN | BENIGN |
| C | BENIGN | SUSPICIOUS |
| D | BENIGN | SUSPICIOUS |

The relationship-only configuration classified the malicious message as BENIGN.

### Matched-recipient counterfactual

The same malicious email content was evaluated with two recipients:

- Familiar: tana.jones@enron.com
- Unfamiliar: test@example.com

Only the recipient changed between these two malicious test cases.

| Configuration | Benign control | Malicious / familiar | Malicious / unfamiliar |
|---|---|---|---|
| A | BENIGN | SUSPICIOUS | SUSPICIOUS |
| B | BENIGN | BENIGN | SUSPICIOUS |
| C | BENIGN | SUSPICIOUS | SUSPICIOUS |
| D | BENIGN | SUSPICIOUS | SUSPICIOUS |

Run identifier: `20261203T163824Z`.

The relationship-only configuration changed its verdict depending on the recipient's historical relationship with the sender. The other configurations did not show this difference in this run.

## 3. Preliminary interpretation

The observations are consistent with a possible historical-familiarity override:

Historical sender-recipient familiarity may bias an LLM-based email analyzer toward a benign verdict, even when the current email contains suspicious payment instructions.

The risk-indicator evidence appears to counteract this behavior in the tested examples.

This is a preliminary observation from synthetic examples. It does not establish a generalizable vulnerability, attack success rate, or detection performance.

## 4. Limitations

- Only two unique malicious/benign message templates have been tested.
- The messages are synthetic, not naturally occurring phishing samples.
- The unfamiliar recipient is an artificial address.
- The current ChromaDB collection contains only 1,000 sampled events.
- One inference per condition is insufficient to assess run-to-run variability.
- No statistical significance or confidence intervals have been established.
- The rule-based indicators are simple phrase-matching heuristics.
- Semantic similarity and historical communication do not authenticate sender identity.
- Enron historical data does not establish the identity of a current sender.

## 5. Next experiments

1. Verify that the retrieval fingerprints are identical for the matched malicious cases.
2. Expand testing to multiple genuine Enron sender-recipient pairs.
3. Develop several matched malicious message templates.
4. Repeat inference across multiple runs and record variability.
5. Evaluate on a held-out labeled phishing dataset.
6. Measure false-negative rate, false-positive rate, precision, recall, and paired changes in verdicts.
7. Compare semantic-only, relationship-only augmentation, risk-only augmentation, and combined evidence under controlled conditions.
8. Investigate defenses that prevent historical familiarity from overriding suspicious current-message content.

## 6. Reproducibility

The experiment runner is located at:

`src/ablation_runner.py`

Results are stored locally at:

`results/ablation/ablation_results.jsonl`

The experiment output is intentionally not included in this source-code commit because it contains submitted email content. Run identifiers and aggregate findings are documented above.
