# Dataset Audit Decision: Nazario_5

## Dataset
Nazario_5.csv

## Size
3,065 emails:
- 1,565 phishing candidates
- 1,500 legitimate candidates

## Findings
1. All phishing emails overlap with Nazario.csv.
2. 298 legitimate emails overlap with CEAS legitimate emails.
3. Legitimate dates range from 1992 to 2008.
4. Phishing dates range from 2015 to 2022.
5. No temporal overlap between the two classes.
6. Zero legitimate emails have a positive URL count.
7. 1,423 phishing emails have a positive URL count.
8. Phishing body lengths contain extreme outliers.

## Decision
Do not use Nazario_5 as the primary benchmark for phishing
detection performance.

Retain it for exploratory analysis and dataset-bias experiments.

## Scientific rationale
Class labels are strongly associated with collection period
and URL availability. A classifier could exploit these shortcuts
instead of learning phishing-specific characteristics.

## Next action
Identify a better benchmark with comparable collection periods,
documented labels, source provenance, and both legitimate and
phishing examples.
