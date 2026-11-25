# MeAJOR Dataset Audit - Date Investigation

## Dataset
MeAJOR v2.0
108,685 records

## Date field
The published documentation identifies the date field as
an RFC 2822 email-header timestamp.

## Findings
- 446 timestamps fall outside the provisional 1990-2010 audit window.
- 412 are earlier than 1990.
- 34 are later than 2010.
- Extreme values include 1889, 1898, 2034 and 2102.
- Anomalies are concentrated in phishing-labelled records
  within particular source collections.

## Interpretation
The Date header is not independently verified chronological
ground truth. The anomalies may originate from manipulated
email headers or collection/preprocessing problems.

The current evidence cannot distinguish these explanations.

## Research decision
1. Preserve original timestamps.
2. Do not silently correct suspicious dates.
3. Do not use these timestamps as trusted chronological ground truth.
4. Investigate timestamp reliability before temporal experiments.
5. Record timestamp validity as a separate feature in future experiments.

## Additional limitation
The released dataset contains three source labels:
trec5, trec6 and trec7, although its documentation describes
five source collections.

## Status
MeAJOR remains our strongest candidate for a source-aware
phishing detection benchmark, pending further validation.
