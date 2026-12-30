<a href="https://github.com/sinanugur/easydecon"><img src="figures/easydecon-logo.png" alt="EasyDecon" align="right" width="102"></a>

# Fine-tuning Qwen for spatial transcriptomics

[EasyDecon](https://github.com/sinanugur/easydecon) was used to estimate which cell types contributed RNA to each spot in triple-negative breast cancer tissue. Could **Qwen2.5-7B-Instruct** explain those scores without mistaking RNA detection for evidence of viable cells?

![Three H&E sections with the 13 spots in each selected region outlined in blue or orange](figures/sections.jpg)

*H&E sections from [ST TNBC](https://zenodo.org/records/14204217). Each colour marks one 13-spot region. Qwen received the measurements as text.*

## How did we organise the experiment?

```text
                   20 regions · 10 patients
                             │
          ┌──────────────────┼──────────────────┐
       Training          Validation           Test
      14 regions          2 regions          4 regions
      7 patients          1 patient          2 patients
      R01–R04             R19–R20            R05–R06
      R07–R16                                R17–R18
          │                  │                  │
    Fit adapters       Select epoch       Compare models
```

I ran EasyDecon independently on each section and combined its scores with pathology annotations, RNA counts and gene programme ranks. I trained two QLoRA adapters on the same 14 regions. One used 168 exercises across five tasks. The other used only the 14 interpretation answers.

<details>
<summary>Where are the 20 regions? How were they selected?</summary>

![The ten capture grids showing the two regions selected on each section](figures/regions.png)

I chose two contrasting tissue categories per section before looking at RNA. For each category I selected the 13-spot neighbourhood with the largest share of that tissue, requiring at least 80% usable area and no overlap between regions. Grey dots show the other capture spots. [Region coordinates and tissue shares](data/regions.csv)

</details>

| Training setting | Value |
|---|---|
| Frozen Qwen weights | 4-bit NF4, BF16 compute |
| LoRA | Rank 16, 40.4 million trainable parameters |
| Optimiser | AdamW, learning rate 0.00005 |
| Peak GPU memory, interpretation run | 19.03 GiB on one RTX 3090 |

## Before and after fine-tuning

In validation region **R20**, the matrix panel ranked at the 95th percentile or higher. Here’s how Qwen described it.

| Original Qwen | Interpretation adapter, epoch 10 |
|---|---|
| “Ranks at percentiles 95.0–96.2 among section windows, indicating high confidence in spatial RNA measurements.” | “The matrix grade is Stable with multiple genes in 7/13 spots.” |

The original answer confused rank with confidence. The adapter reported coverage correctly, but elsewhere it mistook a count of nine spots for a location. [Full answers](results/checkpoint_answers.jsonl)

## Results

![Training loss and validation scores over 30 epochs](figures/learning.png)

The validation biology score peaked at epoch 10. By epoch 20, the adapter reproduced all three monitored training answers verbatim. **Neither adapter improved biological reasoning on the two test patients.** All three models missed that the smaller chemokine panel in R17 was part of the larger one.

| Model | Correct numerical claims | Biology points / 12 | Overall mean / 10 |
|---|---:|---:|---:|
| Original Qwen | 51/80 | 3.5 | 3.25 |
| Multitask | 9/27 | 2.0 | 3.50 |
| Interpretation only, epoch 10 | 12/22 | 1.5 | 3.75 |

One AI reviewer scored four test regions with model names hidden. The overall rubric also rewards clarity and restraint. With two test patients, the small differences in overall scores are inconclusive.

[Methods](docs/methods.md) · [R07 and R19 examples](docs/examples.md) · [Test answers](results/test_answers.jsonl) · [Scoring audit](results/test.csv) · [Run the code](docs/running.md)
