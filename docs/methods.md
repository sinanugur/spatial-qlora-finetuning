# From tissue sections to training examples

[Overview](../README.md) · [Worked examples](examples.md) · [Run the code](running.md)

## Sampling and evidence

The source was [David Venet’s ST TNBC dataset](https://zenodo.org/records/14204217), described by [Wang et al. (2024)](https://www.nature.com/articles/s41467-024-54145-w). We used ten sections with 8,116 capture spots. This was a convenience sample. The selected regions cannot estimate tissue prevalence.

For each region, the question was how to reconcile three measurements.

| Measurement | Meaning |
|---|---|
| Tissue area | Fraction of annotated pixels after excluding background, holes and artefacts |
| RNA counts | Detected molecules and the number of spots where each gene was detected |
| [EasyDecon](https://github.com/sinanugur/easydecon) support | Relative support for reference labels in each spot. A score of zero cannot rule out a cell type. |

The full-section fits used EasyDecon 0.1.8, a breast atlas marker table, automatic marker selection, 1,000 permutations and UCell. We retained genes detected in at least ten spots, excluded spots below ten retained counts, normalised to 10,000 per spot and applied log1p. We compared seeds 10 and 41 and checked whether weighting by RNA depth changed the leading label. The [configuration](../data/easydecon.json) records the marker file checksum. The external marker table and raw count matrices are outside this repository.

Programme scores compared each neighbourhood with other windows in its section. At least half the panel genes, with a minimum of two, had to recur in two or more spots each. At least seven spots needed multiple panel genes. I checked rank changes across methods, matched-depth sampling and single-gene omissions. A low rank can be stable. A high rank with sparse coverage cannot establish enrichment.

## Training

Both adapters used Qwen2.5-7B-Instruct, NF4 double quantisation, BF16 compute, rank 16, alpha 32 and dropout 0.05. Only the 40.4 million LoRA parameters were trainable. Each AdamW update combined two regions at a learning rate of 0.00005 with gradient clipping at 1. The loss covered the assistant answer and chat ending.

| Training run | Examples per epoch | Epochs | Updates |
|---|---:|---:|---:|
| Multitask, V6.1 | 168 | 3 | 21 |
| Interpretation only | 14 | 30 | 210 |

V6.1 is the training data version. Each of the 14 regions contributed 12 related exercises. The multitask loss averaged answer losses within each group, then applied weights for biology (35%), numerical reasoning (20%), contradiction detection (20%), correction (15%) and attribution (10%). The [answers](../data/train.jsonl) are AI-assisted drafts based on measured evidence and [curated studies](../data/literature.json). They have not been independently adjudicated.

## Checkpoint selection

![Loss fell as the model memorised training answers. Validation biology peaked at epoch 10.](../figures/learning.png)

The left panel compares training loss before each update, averaged over the epoch, with loss after the epoch on the same 14 targets with dropout disabled. The right panel uses generated text. At epoch 10 the model reproduced R07 and R11 exactly and earned 3.5/6 on R19 and R20. At epoch 30 it reproduced R07, R11 and R14 exactly but earned 2/6 on validation. We selected epoch 10 using validation biology.

[Checkpoint scores](../results/checkpoints.csv) · [Validation review](../results/validation.csv) · [Generated answers](../results/checkpoint_answers.jsonl)

## Four test regions

The original test used longer evidence tables than the compact validation prompts. We reused the original Qwen and multitask outputs when adding epoch 10. Within this comparison all models received the same token IDs, in one batch of four, with greedy decoding, a 1.15 repetition penalty applied only to generated tokens and a 1,536-token limit. The archived runs used an A40 and epoch 10 used an L40S.

| Region | What a good answer needed to explain |
|---|---|
| R05 | Epithelial and myeloid RNA can coexist. A hypoxia-associated transcript pattern does not establish oxygen tension. |
| R06 | Plasma-cell support in necrotic tissue cannot establish viability. Both the B/plasma and hypoxia panels failed coverage checks. |
| R17 | The lymphoid trio belongs to the larger chemokine panel. Their high ranks share evidence. |
| R18 | Zero T/NK support cannot establish immune exclusion. The matrix rank was reliably low. |

We counted distinct numerical statements with the right values, units and denominators. Original Qwen listed 38 quantities on R06 alone. Giving each region equal weight instead of pooling claims changed numerical accuracy to 50.8% for original Qwen, 29.4% for multitask and 59.4% for epoch 10.

The biology review awarded 0, ½ or 1 point on each of three decisions per region. The separate overall rubric scored directness, measurement fidelity, grade and direction, biological restraint and clarity from 0 to 2. See the [decision criteria](scoring.md) and [per-answer audit](../results/test.csv).

The test patients never entered training. The same reviewer had already examined the original comparison. Two earlier answers changed by one point each on re-review, enough to reverse the order of the first two models. This pilot shows how to check for memorisation and unsupported claims. It cannot establish a clinical benefit or a dependable ranking of models.
