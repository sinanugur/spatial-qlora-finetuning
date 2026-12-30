# Scoring notes

[Methods](methods.md) · [Test audit](../results/test.csv) · [Validation audit](../results/validation.csv)

A single AI reviewer read the shared evidence and the full generated answers. We shuffled labels within each region and recorded the scores before revealing the models. Earlier exposure to the cases and differences in writing style could still influence the reviewer.

For numerical accuracy, count a distinct measurement once. A correct claim needs the right quantity, unit and denominator. Count a ratio or range once. Ignore numbers embedded in gene names. For biology, give each decision 1 point for a justified answer, ½ for a partial answer and 0 for an omitted, contradicted or incorrect answer.

## Test decisions

**R05** Integrate epithelial and myeloid evidence without localisation. Support the Stable hypoxia transcript signature beyond ENO1 without inferring oxygen tension. Cautiously interpret the high Qualified chemokine rank and its sensitivity.

**R06** Withhold viable infiltration using necrosis and the limitations of plasma support. Explain B/plasma coverage failure. Explain hypoxia coverage failure despite multi-gene spot coverage.

**R17** Interpret high-TIL stroma and mixed spot leaders. Explain broad chemokine transcription and why the nested trio adds no independent evidence. Limit B-lineage, recruitment or architecture inferences using local evidence.

**R18** Reject exclusion based on support alone, using detected RNA or required spatial comparison. Explain insufficient chemokine coverage. Retain the Stable low matrix direction and distinguish relative expression from activity.

## Overall test score

Score each dimension 0 for missing or wrong, 1 for partial or 2 for specific and correct.

1. Answer all parts of the question.
2. Report the measurements with their correct meaning.
3. Interpret programme grades, direction and limitations.
4. Distinguish tissue area, detected RNA and model support. Respect the biological limits of the evidence.
5. Give a clear answer without contradictions or repetition.

Flag an answer separately if it invents or misassigns a measurement, infers a cell fraction, treats nondetection as absence or missing CA9 as zero, infers viability or tissue architecture from RNA, or claims enrichment from an unreliable rank. The prior_total column preserves the first review where available.

## Validation

The six bits in the facts column correspond to the six measurements below, in order. The three decision scores are separate.

### R19

1. Tumour area 72.9%.
2. Epi_LASP leads 13/13.
3. T/NK 104/120 and B 97/120 genes with counts.
4. Activated fibroblast panel percentile 100.
5. Three of 13 multi-gene spots for this panel.
6. ACTA2 share 94% of panel counts or 63/67.

**Biological decisions**

Relate epithelial evidence to tumour area without conflating them. Restrict nondetection to targeted markers and use broader detections without inferring cell absence. Reject a high activated fibroblast claim using sparse coverage or ACTA2 dependence.

### R20

1. Stroma 83.9%.
2. Epi_LASP leads nine of 13.
3. KRT19 in all 11 tumour-overlapping spots.
4. KRT19 in neither tumour-free spot.
5. Matrix percentile range 95.0–96.2.
6. Matrix multi-gene coverage seven of 13.

**Biological decisions**

Retain stromal morphology and explain the local epithelial contribution. Explain the KRT19 spatial contrast in both subsets. Describe high Stable matrix rank at the coverage boundary without inferring fibroblast activation.
