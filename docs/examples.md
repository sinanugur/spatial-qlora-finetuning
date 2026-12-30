# One training example and one validation answer

[Project overview](../README.md) · [Final experiment](methods.md)

These examples come from the first 14-answer pilot (V3). They explain why we added numerical reasoning exercises to the next dataset.

## R07 · What did the model learn from?

> How do the collagen and keratin signals fit together? Should the very high chemokine percentile change the interpretation?

The prompt included the tissue annotation, relative cell-type support, gene counts and programme grades. Here is the full draft target.

> Cellular and acellular stroma cover 40.7% and 33.9% of the annotated area, alongside 25.4% tumour. Fibroblasts lead eight spots, yet Epi_LASP has higher mean support, 0.5145 versus 0.4037. COL1A1 and KRT19 overlap in all 13 spots. The matrix rank is Qualified at 69.0–75.9, with up to 17.2 points of movement after a gene omission. I would describe a mixed field with widespread matrix transcription. The chemokine percentile of 100 rests on just 14 UMIs, two recurrent genes and one multi-gene spot. That is Insufficient for a regional chemokine claim. Fibroblast activation also lacks spatial coverage.

The tokenizer produced 1,514 tokens. Qwen could read the first 1,331 as context. The training code masked those positions with `-100`, so only the remaining 183 answer and ending tokens contributed to the loss. At each step, the model predicted the next token given the preceding text. Gradients updated the LoRA weights.

## R19 · Did the answer improve?

> Which findings agree across morphology and RNA? How should we report lymphoid nondetection and the activated fibroblast ranking?

At inference the model received the question and evidence alone. These are verbatim excerpts from its two responses.

| Original Qwen | First adapter |
|---|---|
| “The fibroblast marker ACTA2 is detected with a mean of 94.0% UMI share, indicating high expression.” | “The activated fibroblast rank is Insufficient, with no shift on omission of ACTA2.” |

ACTA2 accounted for 94% of the panel counts. Removing it shifted the rank by **75.5 percentile points**. Only three spots had multiple panel genes, below the required seven. The adapter recognised the Insufficient grade and got the effect of removing ACTA2 wrong.

The answer shrank from 1,074 to 135 tokens. Both received 3/10 when the reviewer assessed up to the first 384 tokens. Later experiments scored the full answers.
