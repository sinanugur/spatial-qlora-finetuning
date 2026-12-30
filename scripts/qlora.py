"""Train the two QLoRA adapters or generate answers from saved weights."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig,
    LogitsProcessorList, RepetitionPenaltyLogitsProcessor, set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
CHECKPOINTS = (1, 3, 5, 10, 15, 20, 30)
SEED = 42


def records(name):
    with (DATA / name).open() as f:
        return [json.loads(line) for line in f]


def encode(tok, row):
    prefix = tok.apply_chat_template(row["prompt"], add_generation_prompt=True)
    ids = tok.apply_chat_template(row["prompt"] + row["completion"])
    n = len(prefix)
    assert ids[:n] == prefix and n < len(ids) <= 4096
    assert tok.decode(ids[n:]) == row["completion"][0]["content"] + tok.eos_token + "\n"
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * n + ids[n:]}


def prepare(tok):
    with (DATA / "regions.csv").open() as f:
        regions = {r["region"]: r for r in csv.DictReader(f)}
    split = {s: [i for i, r in regions.items() if r["split"] == s]
             for s in ("train", "validation", "test")}
    assert list(map(len, split.values())) == [14, 2, 4]
    assert sum(len({regions[i]["sample"] for i in ids}) for ids in split.values()) == 10
    assert len({r["sample"] for r in regions.values()}) == 10
    train = {i: {} for i in split["train"]}
    prompts = {}
    for r in records("train.jsonl"):
        i = r["region"]
        if r["subtask"] == "interpretation":
            assert i not in prompts and not train[i]
            prompts[i] = r["prompt"]
        train[i].setdefault(r["task"], []).append(encode(tok, r))
    assert all({k: len(v) for k, v in group.items()} ==
               dict(biology=3, completeness=4, attribution=1, meaning=1, claim=3)
               for group in train.values())
    assert list(prompts) == split["train"]
    assert sum(sum(t != -100 for t in g["biology"][0]["labels"]) for g in train.values()) == 1763
    evaluation = records("evaluation.jsonl")
    assert [r["region"] for r in evaluation] == split["validation"] + split["test"]
    prompts.update({r["region"]: r["prompt"] for r in evaluation})
    monitor = {**split, "train": ["R07", "R11", "R14"]}
    hashes = json.loads((DATA / "prompt_hashes.json").read_text())
    batches = {}
    for name, ids in monitor.items():
        batch = tok.apply_chat_template([prompts[i] for i in ids], padding=True,
                                        add_generation_prompt=True, return_tensors="pt",
                                        return_dict=True)
        assert hashlib.sha256(batch.input_ids.numpy().tobytes()).hexdigest() == hashes[name]
        batches[name] = ids, batch
    return train, batches


def backbone(source):
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        **source, quantization_config=quant, device_map={"": 0},
        dtype=torch.bfloat16, attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    assert not any(p.requires_grad for p in model.parameters())
    return model


@torch.no_grad()
def predict(model, tok, batches, names, out):
    model.eval()
    cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=1536, use_cache=True,
                           pad_token_id=tok.pad_token_id, eos_token_id=model.generation_config.eos_token_id)
    for name in names:
        regions, batch = batches[name]
        width = batch.input_ids.shape[1]
        penalty = RepetitionPenaltyLogitsProcessor(1.15, prompt_ignore_length=width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(**batch.to(model.device), generation_config=cfg,
                                 logits_processor=LogitsProcessorList([penalty]))
        with (out / f"{name}.jsonl").open("x") as f:
            for region, seq in zip(regions, ids[:, width:].tolist(), strict=True):
                n = next((j for j, t in enumerate(seq) if t in cfg.eos_token_id), len(seq))
                answer = dict(region=region, answer=tok.decode(seq[:n]), tokens=n,
                              stop="eos" if n < len(seq) else "limit")
                print(json.dumps(answer, ensure_ascii=False), file=f)


def train_adapter(base, tok, train, batches, mode, out):
    multi = mode == "multitask"
    weights = json.loads((DATA / "weights.json").read_text()) if multi else {"biology": 1.0}
    checkpoints = [3] if multi else CHECKPOINTS
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear",
                                           r=16, lora_alpha=32, lora_dropout=0.05, bias="none"))
    model.config.use_cache = False
    if multi:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 40_370_176
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0, foreach=False)
    rng = random.Random(SEED)

    def loss(row):
        batch = {k: torch.tensor([v], device=model.device) for k, v in row.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**batch).loss

    with (out / "loss.csv").open("x") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train", "fitted"])
        if not multi:
            model.eval()
            with torch.no_grad():
                initial = sum(loss(g["biology"][0]).item() for g in train.values()) / len(train)
            log.writerow([0, "", initial])
        for epoch in range(1, max(checkpoints) + 1):
            model.train()
            order = rng.sample(list(train), len(train))
            total = 0.0
            for j in range(0, len(order), 2):
                pair = order[j:j + 2]
                optimizer.zero_grad(set_to_none=True)
                for task, weight in weights.items():
                    if task == "biology":
                        # The original run processed both interpretations before follow-ups.
                        rows = [train[i][task][0] for i in pair]
                        if multi:
                            rows.extend(r for i in pair for r in train[i][task][1:])
                    else:
                        rows = [r for i in pair for r in train[i][task]]
                    for row in rows:
                        value = loss(row) * (weight / len(rows))
                        value.backward()
                        total += value.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                fitted = "" if multi else sum(loss(g["biology"][0]).item()
                                              for g in train.values()) / len(train)
            log.writerow([epoch, total / 7, fitted])
            f.flush()
            print(epoch, total / 7, fitted, flush=True)
            if epoch in checkpoints:
                folder = out / f"epoch-{epoch}"
                model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
                if not multi:
                    model.config.use_cache = True
                    predict(model, tok, batches, ["train", "validation"], folder)
                    model.config.use_cache = False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "interpretation", "multitask", "test"])
    p.add_argument("--model", type=Path, help="Existing local copy of the pinned Qwen model")
    p.add_argument("--out", type=Path, help="New output directory")
    p.add_argument("--adapter", type=Path, help="Saved checkpoint for test, omit for original Qwen")
    args = p.parse_args()
    if args.adapter and args.action != "test":
        p.error("--adapter applies only to test")
    if args.action != "check" and (not args.out or args.out.exists()):
        p.error("provide a new directory with --out")
    set_seed(SEED)
    source = dict(pretrained_model_name_or_path=MODEL, revision=REVISION)
    if args.model:
        source = dict(pretrained_model_name_or_path=str(args.model), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(**source, padding_side="left")
    train, batches = prepare(tok)
    print("Verified 168 records, answer masks, patient splits and three prompt batches.")
    if args.action == "check":
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("Training and generation require a BF16-capable CUDA GPU")
    args.out.mkdir(parents=True)
    model = backbone(source)
    if args.action == "test":
        if args.adapter:
            model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        predict(model, tok, batches, ["test"], args.out)
    else:
        train_adapter(model, tok, train, batches, args.action, args.out)


if __name__ == "__main__":
    main()
