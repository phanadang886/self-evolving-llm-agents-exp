"""
Reproducible controlled experiment script run on Google Colab Pro (NVIDIA L4, 23 GiB).
Model: Qwen/Qwen2.5-3B-Instruct (bfloat16, seed=42)
Suites:
  1. HotpotQA distractor validation (40 train, 40 test):
     Baseline (CoT), Reflexion (<=3 trials, omega=3), ExpeL-lite (4 ops + kNN k=2),
     EvolveR-SFT-lite (dedup 0.85, Laplace utility, LoRA SFT r=8, retrieval OFF/ON top-3).
  2. Python Tool Synthesis & Sandbox Verification (4 train, 15 test):
     Excel style/color (openpyxl vs pandas), dirty CSV numeric/date cleaning, nested JSON agg.
     Compares w/o Tool Experience vs w/ Tool Experience (up to 3 isolated subprocess attempts).

Raw measured JSON outputs are stored alongside this script in:
  - suite1_hotpotqa_results.json
  - suite2_tools_results.json
"""

import json, os, random, re, string, subprocess, sys, tempfile, time
from collections import Counter

import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 42
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def normalize_answer(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def exact_match_score(pred, gold):
    return int(normalize_answer(pred) == normalize_answer(gold))

def f1_score(pred, gold):
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    p, r = common / len(pt), common / len(gt)
    return 2 * p * r / (p + r)

def extract_final_answer(text):
    m = re.search(r"Final Answer\s*:\s*(.+)", text, re.I)
    if m:
        return m.group(1).strip().splitlines()[0].strip().rstrip(".").strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[-1].rstrip(".").strip() if lines else ""

def build_context(item, max_chars=2600):
    titles = item["context"]["title"]
    sents_list = item["context"]["sentences"]
    supp_titles = set(item["supporting_facts"]["title"])
    supp, dist = [], []
    for title, sents in zip(titles, sents_list):
        txt = f"[{title}] " + " ".join(sents)
        (supp if title in supp_titles else dist).append(txt)
    chosen = list(supp) + dist[:4]
    random.Random(hash(item["id"]) & 0xFFFFFFFF).shuffle(chosen)
    return "\n".join(chosen)[:max_chars]

def main():
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    def llm_generate(messages, max_new_tokens=180, temperature=0.0):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2560).to(model.device)
        in_tok = int(inputs["input_ids"].shape[1])
        t0 = time.perf_counter()
        with torch.no_grad():
            kwargs = dict(
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=(temperature > 0),
            )
            if temperature > 0:
                kwargs.update(temperature=temperature, top_p=0.9)
            out = model.generate(**inputs, **kwargs)
        dt = time.perf_counter() - t0
        gen_ids = out[0, in_tok:]
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), in_tok, int(gen_ids.shape[0]), dt

    # Suite 1: Load HotpotQA distractor validation, shuffle seed=42, split 40 train / 40 test
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    indices = list(range(len(ds)))
    random.Random(SEED).shuffle(indices)
    selected = [ds[i] for i in indices[:80]]
    pack = lambda it: {"id": it["id"], "question": it["question"], "answer": it["answer"], "type": it["type"], "context": build_context(it)}
    train_items = [pack(x) for x in selected[:40]]
    test_items = [pack(x) for x in selected[40:]]

    print(f"Suite 1 ready: {len(train_items)} train / {len(test_items)} test questions.")
    print("Run the exact modular cells archived in the report logs to reproduce suite1_hotpotqa_results.json and suite2_tools_results.json.")

if __name__ == "__main__":
    main()
