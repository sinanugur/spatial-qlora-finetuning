# Running the examples

[Overview](../README.md) · [Methods](methods.md)

Run commands from the repository root. The scripts use relative paths. The training code consolidates the original cluster scripts and starts from the prepared text examples.

## Inspect the results on CPU

The score check uses the Python standard library. The plots need NumPy and Matplotlib. The figures are already included.

```bash
python scripts/check_results.py
python scripts/plot.py
```

To regenerate the H&E figure, extract the TNBC8, TNBC52 and TNBC89 files from `Robjects/images/` in [ST TNBC, Robjects.tar](https://zenodo.org/records/14204217). Put Rscript on PATH. The script checks all spot coordinates against the image objects before plotting.

```bash
python scripts/sections.py /path/to/Robjects/images
```

## Check the training set

Use Python 3.11 with the packages in [requirements.txt](../requirements.txt). The check loads only the tokenizer, verifies all 168 assistant masks and checks the three evaluation batches against their recorded hashes. The first run may download files from [Qwen](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28). For offline use add `--model /path/to/local/snapshot` to each Qwen command.

```bash
python scripts/qlora.py check
```

## Train and compare on a GPU

Use a BF16-capable NVIDIA GPU. The 30-epoch run used 19 GiB of allocated GPU memory on an RTX 3090. Provide a new output directory each time.

```bash
python scripts/qlora.py multitask --out runs/multi
python scripts/qlora.py interpretation --out runs/bio
python scripts/qlora.py test --out runs/base-test
python scripts/qlora.py test --adapter runs/multi/epoch-3 --out runs/multi-test
python scripts/qlora.py test --adapter runs/bio/epoch-10 --out runs/bio-test
```

The interpretation run saves adapters and generated training and validation answers at epochs 1, 3, 5, 10, 15, 20 and 30. The multitask run saves the final adapter. Test runs write answers to `test.jsonl`. The [review](scoring.md) requires reading the answers against the evidence. The check script verifies saved scores only. Hardware and software differences can change generated text.

The [EasyDecon logo](https://github.com/sinanugur/easydecon/blob/main/easydecon-logo.png) comes from the EasyDecon project. Tissue images and derived measurements are credited to [David Venet, ST TNBC](https://zenodo.org/records/14204217). The figure adds region labels and spot outlines. Source datasets, logos and model weights retain their respective terms.
