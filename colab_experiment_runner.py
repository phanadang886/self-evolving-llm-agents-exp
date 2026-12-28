"""
Kịch bản Python đầy đủ cho thực nghiệm kiểm chứng có kiểm soát (Mục 4.8).
Nhóm 7, INT3209E 3 - Trường Đại học Công nghệ, ĐHQGHN (UET-VNU).

Cấu hình đã chạy: Google Colab Pro (NVIDIA L4 23 GiB, Python 3.13),
mô hình Qwen/Qwen2.5-3B-Instruct (bfloat16, seed=42), all-MiniLM-L6-v2.

Lưu ý: Nên đặt PYTHONHASHSEED=42 trước khi chạy để cố định thứ tự
xáo trộn các đoạn văn gây nhiễu giữa các phiên Python:
    PYTHONHASHSEED=42 python colab_experiment_runner.py
"""

import os

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ==================================================================
    # Cell 1: Setup & load Qwen/Qwen2.5-3B-Instruct (bfloat16) + all-MiniLM-L6-v2
    import subprocess, sys, time, json, os, re, string, random
    from collections import Counter

    print("=== GPU CHECK ===")
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"]).decode())

    pkgs = []
    for mod, pip_name in [("peft", "peft"), ("datasets", "datasets"), ("sentence_transformers", "sentence-transformers"), ("openpyxl", "openpyxl"), ("accelerate", "accelerate")]:
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pip_name)
    if pkgs:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)

    import torch
    import numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from sentence_transformers import SentenceTransformer

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    def llm_generate(messages, max_new_tokens=220, temperature=0.0):
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2560).to(model.device)
        in_tok = int(inputs["input_ids"].shape[1])
        t_start = time.perf_counter()
        with torch.no_grad():
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
            else:
                gen_kwargs["do_sample"] = False
            out = model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - t_start
        gen_ids = out[0, in_tok:]
        out_tok = int(gen_ids.shape[0])
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, in_tok, out_tok, elapsed

    print("Sanity check:", llm_generate([{"role": "user", "content": "What is the capital of France? Answer after 'Final Answer:'"}], max_new_tokens=40))

    # ==================================================================
    # Cell 2: Suite 1A - HotpotQA distractor (40 train / 40 test), Baseline & Reflexion + train collection
    from datasets import load_dataset

    def normalize_answer(s):
        def remove_articles(text): return re.sub(r'\b(a|an|the)\b', ' ', text)
        def white_space_fix(text): return ' '.join(text.split())
        def remove_punc(text): return ''.join(ch for ch in text if ch not in set(string.punctuation))
        return white_space_fix(remove_articles(remove_punc(str(s).lower())))

    def exact_match_score(pred, gold):
        return int(normalize_answer(pred) == normalize_answer(gold))

    def f1_score(pred, gold):
        pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
        if not pt and not gt: return 1.0
        if not pt or not gt: return 0.0
        common = sum((Counter(pt) & Counter(gt)).values())
        if common == 0: return 0.0
        p, r = common / len(pt), common / len(gt)
        return 2 * p * r / (p + r)

    def extract_final_answer(text):
        m = re.search(r'Final Answer\s*:\s*(.+)', text, re.I)
        if m: return m.group(1).strip().splitlines()[0].strip().rstrip('.').strip()
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        return lines[-1].rstrip('.').strip() if lines else ""

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    indices = list(range(len(ds)))
    random.Random(42).shuffle(indices)

    def build_context(item, max_chars=2600):
        titles = item["context"]["title"]
        sents_list = item["context"]["sentences"]
        supp_titles = set(item["supporting_facts"]["title"])
        supp_blocks, dist_blocks = [], []
        for title, sents in zip(titles, sents_list):
            txt = f"[{title}] " + " ".join(sents)
            (supp_blocks if title in supp_titles else dist_blocks).append(txt)
        chosen = list(supp_blocks) + dist_blocks[:4]
        random.Random(hash(item["id"]) & 0xFFFFFFFF).shuffle(chosen)
        return "\n".join(chosen)[:max_chars]

    selected = [ds[i] for i in indices[:80]]
    pack_item = lambda it: {"id": it["id"], "question": it["question"], "answer": it["answer"], "type": it["type"], "context": build_context(it)}
    train_items = [pack_item(x) for x in selected[:40]]
    test_items = [pack_item(x) for x in selected[40:]]

    SYS_QA = (
        "You are a careful multi-hop question answering agent. "
        "Use ONLY the provided context passages. Reason briefly in 2-4 sentences, verify intermediate entities, "
        "and end with a single line exactly in the format:\nFinal Answer: <short exact answer>"
    )

    def make_qa_prompt(item, guidance="", memory_list=None, examples=None):
        parts = []
        if guidance:
            parts.append(f"Reusable Guidelines:\n{guidance}\n")
        if examples:
            ex_strs = [f"Example Question: {ex['question']}\nExample Reasoning: {ex['short_trace']}\nFinal Answer: {ex['answer']}" for ex in examples]
            parts.append("Similar Solved Examples:\n" + "\n---\n".join(ex_strs) + "\n")
        if memory_list:
            parts.append("Self-Reflections from Previous Failed Attempts:\n" + "\n".join(f"- {m}" for m in memory_list) + "\n")
        parts.append(f"Context:\n{item['context']}\n\nQuestion: {item['question']}\nThink briefly and end with 'Final Answer: <short exact answer>'.")
        return "\n".join(parts)

    def run_reflect(item, traj_text, pred_ans):
        msgs = [
            {"role": "system", "content": "You analyze failed multi-hop QA attempts. Write 1-2 concise sentences identifying the mistake and how to find the right answer next time. Do NOT invent answers."},
            {"role": "user", "content": f"Question: {item['question']}\nYour previous reasoning:\n{traj_text[:700]}\nExtracted wrong answer: {pred_ans}\nResult: INCORRECT.\nWrite a brief self-reflection:"},
        ]
        return llm_generate(msgs, max_new_tokens=90, temperature=0.0)

    def eval_baseline_and_reflexion(items, max_trials=3, omega=3, collect_train=False):
        base_res, refl_res, train_records = [], [], []
        for it in items:
            text0, it0, ot0, dt0 = llm_generate([{"role": "system", "content": SYS_QA}, {"role": "user", "content": make_qa_prompt(it)}], max_new_tokens=180)
            pred0 = extract_final_answer(text0)
            em0, f1_0 = exact_match_score(pred0, it["answer"]), f1_score(pred0, it["answer"])
            base_res.append({"id": it["id"], "em": em0, "f1": f1_0, "in_tok": it0, "out_tok": ot0, "tot_tok": it0+ot0, "lat": dt0, "pred": pred0, "trace": text0})
            tot_in, tot_out, tot_lat = it0, ot0, dt0
            mem, trials = [], [{"trial": 0, "trace": text0, "pred": pred0, "em": em0, "f1": f1_0}]
            best_em, best_f1, final_pred, last_trace, last_pred = em0, f1_0, pred0, text0, pred0
            t = 1
            while best_em == 0 and t < max_trials:
                sr, sit, sot, sdt = run_reflect(it, last_trace, last_pred)
                tot_in += sit; tot_out += sot; tot_lat += sdt
                mem = (mem + [sr])[-omega:]
                txtt, itt, ott, dtt = llm_generate([{"role": "system", "content": SYS_QA}, {"role": "user", "content": make_qa_prompt(it, memory_list=mem)}], max_new_tokens=180)
                tot_in += itt; tot_out += ott; tot_lat += dtt
                predt = extract_final_answer(txtt)
                emt, f1t = exact_match_score(predt, it["answer"]), f1_score(predt, it["answer"])
                trials.append({"trial": t, "sr": sr, "trace": txtt, "pred": predt, "em": emt, "f1": f1t})
                last_trace, last_pred, best_em, best_f1, final_pred = txtt, predt, emt, f1t, predt
                t += 1
            refl_res.append({"id": it["id"], "em": best_em, "f1": best_f1, "in_tok": tot_in, "out_tok": tot_out, "tot_tok": tot_in+tot_out, "lat": tot_lat, "trials_used": len(trials), "pred": final_pred})
            if collect_train:
                train_records.append({"item": it, "trials": trials, "success": best_em == 1})
        return base_res, refl_res, train_records

    def summarize_qa(res, name):
        n = len(res)
        em = sum(r["em"] for r in res) / n * 100
        f1 = sum(r["f1"] for r in res) / n * 100
        avg_tot = sum(r["tot_tok"] for r in res) / n
        out = {
            "method": name, "n": n, "em_pct": round(em, 2), "f1_pct": round(f1, 2),
            "avg_in_tok": round(sum(r["in_tok"] for r in res) / n, 1),
            "avg_out_tok": round(sum(r["out_tok"] for r in res) / n, 1),
            "avg_tot_tok": round(avg_tot, 1),
            "avg_lat_s": round(sum(r["lat"] for r in res) / n, 2),
            "tok_per_success": round(avg_tot / (em / 100), 1) if em > 0 else None,
            "em_count": sum(r["em"] for r in res),
        }
        if "trials_used" in res[0]:
            out["avg_trials"] = round(sum(r["trials_used"] for r in res) / n, 2)
        return out

    test_base, test_refl, _ = eval_baseline_and_reflexion(test_items, max_trials=3, omega=3)
    print("TEST Baseline :", summarize_qa(test_base, "Baseline (CoT)"))
    print("TEST Reflexion:", summarize_qa(test_refl, "Reflexion (<=3 trials)"))

    train_base, train_refl, train_records = eval_baseline_and_reflexion(train_items, max_trials=2, omega=3, collect_train=True)
    print("TRAIN Baseline :", summarize_qa(train_base, "Train Baseline"))
    print("TRAIN Reflexion:", summarize_qa(train_refl, "Train Reflexion (<=2)"))

    # ==================================================================
    # Cell 3: Suite 1B - ExpeL-lite (4 operators ADD/UPVOTE/DOWNVOTE/EDIT + kNN k=2 on solved train trajectories)
    solved_train = [r for r in train_records if r["success"]]
    failed_train = [r for r in train_records if not r["success"]]
    fs_pairs = [r for r in train_records if r["trials"][0]["em"] == 0 and r["success"]]

    insight_pool = []
    def update_insights_from_prompt(prompt_text):
        global insight_pool
        cur = "\n".join(f"{i+1}. [{x['score']}] {x['text']}" for i, x in enumerate(insight_pool)) if insight_pool else "(empty)"
        msgs = [
            {"role": "system", "content": (
                "You extract concise reusable multi-hop QA rules from agent trajectories. "
                "Output 1-2 lines using operators:\nADD: <new short rule>\nUPVOTE: <existing rule number>\n"
                "DOWNVOTE: <existing rule number>\nEDIT: <number> | <improved short rule>\nKeep rules general."
            )},
            {"role": "user", "content": f"Current rules:\n{cur}\n\n{prompt_text}\nOutput operators:"},
        ]
        out, _, _, _ = llm_generate(msgs, max_new_tokens=110, temperature=0.0)
        for line in out.splitlines():
            line = line.strip()
            if (m := re.match(r'^ADD\s*:\s*(.+)', line, re.I)) and len(insight_pool) < 8 and len(m.group(1).strip()) > 12:
                insight_pool.append({"text": m.group(1).strip(), "score": 2})
            elif (m := re.match(r'^UPVOTE\s*:\s*(\d+)', line, re.I)) and 0 <= int(m.group(1)) - 1 < len(insight_pool):
                insight_pool[int(m.group(1)) - 1]["score"] += 1
            elif (m := re.match(r'^DOWNVOTE\s*:\s*(\d+)', line, re.I)) and 0 <= int(m.group(1)) - 1 < len(insight_pool):
                insight_pool[int(m.group(1)) - 1]["score"] -= 1
            elif (m := re.match(r'^EDIT\s*:\s*(\d+)\s*\|\s*(.+)', line, re.I)) and 0 <= int(m.group(1)) - 1 < len(insight_pool):
                idx = int(m.group(1)) - 1
                insight_pool[idx]["text"] = m.group(2).strip()
                insight_pool[idx]["score"] += 1
        insight_pool = [x for x in insight_pool if x["score"] > 0]

    for r in fs_pairs:
        update_insights_from_prompt(f"Same task FAILED then SUCCEEDED:\nQ: {r['item']['question']}\nFail: {r['trials'][0]['trace'][:260]}\nSuccess: {r['trials'][-1]['trace'][:260]}")
    for start in range(0, min(len(solved_train), 12), 4):
        summary = "\n".join(f"- Q: {r['item']['question']} | A: {r['item']['answer']} | Reasoning: {r['trials'][-1]['trace'][:150]}" for r in solved_train[start:start+4])
        update_insights_from_prompt(f"Successful trajectories:\n{summary}")

    insight_pool.sort(key=lambda x: -x["score"])
    expel_guidance = "\n".join(f"{i+1}. {x['text']}" for i, x in enumerate(insight_pool[:6]))
    train_embs = embedder.encode([r["item"]["question"] for r in solved_train], normalize_embeddings=True)

    def retrieve_knn(question, k=2):
        sims = train_embs @ embedder.encode([question], normalize_embeddings=True)[0]
        return [{"question": solved_train[i]["item"]["question"], "short_trace": solved_train[i]["trials"][-1]["trace"][:200].replace("\n", " "), "answer": solved_train[i]["item"]["answer"]} for i in np.argsort(-sims)[:k]]

    test_expel = []
    for it in test_items:
        prompt = make_qa_prompt(it, guidance=expel_guidance, examples=retrieve_knn(it["question"], k=2))
        txt, itok, otok, dt = llm_generate([{"role": "system", "content": SYS_QA}, {"role": "user", "content": prompt}], max_new_tokens=150)
        pred = extract_final_answer(txt)
        test_expel.append({"id": it["id"], "em": exact_match_score(pred, it["answer"]), "f1": f1_score(pred, it["answer"]), "in_tok": itok, "out_tok": otok, "tot_tok": itok+otok, "lat": dt, "pred": pred})

    print("Extracted insights:", insight_pool)
    print("TEST ExpeL-lite:", summarize_qa(test_expel, "ExpeL-lite (R0, k=2)"))

    # ==================================================================
    # Cell 4: Suite 1C - EvolveR-SFT-lite (semantic dedup 0.85 + Laplace utility + LoRA SFT r=8 + retrieval OFF/ON)
    from peft import LoraConfig, get_peft_model

    eb_entries, eb_embs = [], []
    def add_principle(text, kind, succ_init=0, use_init=0):
        text = re.sub(r'^[\-\*\d\.\s]+', '', text).strip()
        if len(text) < 18 or len(text) > 220: return "skip"
        v = embedder.encode([text], normalize_embeddings=True)[0]
        if eb_embs:
            sims = np.vstack(eb_embs) @ v
            mx = int(np.argmax(sims))
            if sims[mx] >= 0.85:
                eb_entries[mx]["succ"] += succ_init; eb_entries[mx]["use"] += use_init
                return "merged"
        eb_entries.append({"text": text, "kind": kind, "succ": succ_init, "use": use_init})
        eb_embs.append(v)
        return "added"

    for r in solved_train[:10]:
        p_txt, _, _, _ = llm_generate([
            {"role": "system", "content": "Extract ONE concise general strategy principle (max 20 words, no specific names/years) from this successful multi-hop QA trajectory."},
            {"role": "user", "content": f"Q: {r['item']['question']}\nReasoning: {r['trials'][-1]['trace'][:250]}\nPrinciple:"},
        ], max_new_tokens=40)
        add_principle(p_txt.splitlines()[0], "guiding", succ_init=1, use_init=1)

    for r in failed_train[:8]:
        p_txt, _, _, _ = llm_generate([
            {"role": "system", "content": "Extract ONE concise general cautionary rule (max 20 words, no specific names/years) to avoid the error in this failed multi-hop QA trajectory."},
            {"role": "user", "content": f"Q: {r['item']['question']}\nWrong Reasoning: {r['trials'][0]['trace'][:250]}\nCautionary Rule:"},
        ], max_new_tokens=40)
        add_principle(p_txt.splitlines()[0], "cautionary", succ_init=0, use_init=1)

    for e in eb_entries:
        e["utility"] = round((e["succ"] + 1) / (e["use"] + 2), 3)

    eb_mat = np.vstack(eb_embs)
    def retrieve_eb(question, k=3):
        sims = eb_mat @ embedder.encode([question], normalize_embeddings=True)[0]
        scores = [float(sims[i]) * (0.5 + eb_entries[i]["utility"]) for i in range(len(eb_entries))]
        return "\n".join(f"- [{eb_entries[i]['kind']}] {eb_entries[i]['text']}" for i in np.argsort(scores)[::-1][:k])

    torch.cuda.empty_cache()
    peft_model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"))
    peft_model.train()

    sft_samples = []
    for r in solved_train:
        prompt_str = tokenizer.apply_chat_template([{"role": "system", "content": SYS_QA}, {"role": "user", "content": make_qa_prompt(r["item"], guidance=retrieve_eb(r["item"]["question"], k=3))}], tokenize=False, add_generation_prompt=True)
        ans_str = r["trials"][-1]["trace"]
        if "final answer:" not in ans_str.lower(): ans_str = ans_str.strip() + f"\nFinal Answer: {r['item']['answer']}"
        p_ids = tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=1200)["input_ids"][0]
        a_ids = tokenizer(ans_str + tokenizer.eos_token, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=220)["input_ids"][0]
        sft_samples.append((torch.cat([p_ids, a_ids]), torch.cat([torch.full_like(p_ids, -100), a_ids])))

    opt = torch.optim.AdamW(peft_model.parameters(), lr=2e-4, weight_decay=0.01)
    for ep in range(2):
        opt.zero_grad(); ep_loss = 0.0
        for step, (inp, lbl) in enumerate(sft_samples):
            out = peft_model(input_ids=inp.unsqueeze(0).to(peft_model.device), labels=lbl.unsqueeze(0).to(peft_model.device))
            (out.loss / 4).backward(); ep_loss += float(out.loss.item())
            if (step + 1) % 4 == 0 or (step + 1) == len(sft_samples):
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0); opt.step(); opt.zero_grad()
        print(f"Epoch {ep+1} loss: {ep_loss/len(sft_samples):.4f}")

    peft_model.eval()
    def eval_peft_toggle(use_ret):
        res = []
        for it in test_items:
            p = make_qa_prompt(it, guidance=retrieve_eb(it["question"], k=3) if use_ret else "")
            prompt_text = tokenizer.apply_chat_template([{"role": "system", "content": SYS_QA}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2560).to(peft_model.device)
            in_tok = int(inputs["input_ids"].shape[1])
            ts = time.perf_counter()
            with torch.no_grad():
                out = peft_model.generate(**inputs, max_new_tokens=150, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            dt = time.perf_counter() - ts
            gen_ids = out[0, in_tok:]
            pred = extract_final_answer(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
            res.append({"id": it["id"], "em": exact_match_score(pred, it["answer"]), "f1": f1_score(pred, it["answer"]), "in_tok": in_tok, "out_tok": int(gen_ids.shape[0]), "tot_tok": in_tok+int(gen_ids.shape[0]), "lat": dt, "pred": pred})
        return res

    test_sft_noret = eval_peft_toggle(False)
    print("TEST EvolveR-SFT (no ret):", summarize_qa(test_sft_noret, "EvolveR-SFT-lite (no ret)"))
    test_sft_ret = eval_peft_toggle(True)
    print("TEST EvolveR-SFT (+ret)  :", summarize_qa(test_sft_ret,  "EvolveR-SFT-lite (+ret k=3)"))
    model = peft_model.unload(); model.eval(); del peft_model, opt; torch.cuda.empty_cache()

    # ==================================================================
    # Cell 5: Suite 2 - Mem2Evolve-lite Python Tool Synthesis & Sandbox Verification (4 train / 15 test)
    import tempfile, openpyxl
    from openpyxl.styles import PatternFill, Font

    WORK = "/content/tool_bench"
    os.makedirs(WORK, exist_ok=True)

    def make_excel_color_grid(path, grid_colors, values=None):
        wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Data"
        for r, row in enumerate(grid_colors, 1):
            for c, hex_col in enumerate(row, 1):
                cell = ws.cell(row=r, column=c, value=(values[r-1][c-1] if values else ""))
                if hex_col: cell.fill = PatternFill(start_color=hex_col, end_color=hex_col, fill_type="solid")
        wb.save(path); return path

    def make_excel_styled_table(path, headers, rows, bold_rows=None, red_cells=None):
        wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Report"
        for c, h in enumerate(headers, 1): ws.cell(row=1, column=c, value=h).font = Font(bold=True)
        for r_idx, row in enumerate(rows, 2):
            for c_idx, val in enumerate(row, 1):
                cell = ws.cell(row=r_idx, column=c_idx, value=val)
                if bold_rows and (r_idx - 2) in bold_rows: cell.font = Font(bold=True)
                if red_cells and (r_idx - 2, c_idx - 1) in red_cells: cell.fill = PatternFill(start_color="FF0000", end_color="FF0000", fill_type="solid")
        wb.save(path); return path

    f_train_xl = make_excel_color_grid(f"{WORK}/train_xl.xlsx", [["00FF00","FF0000"],["00FF00","00FF00"]], values=[[1,2],[3,4]])
    f_grid1 = make_excel_color_grid(f"{WORK}/grid1.xlsx", [["00FF00","00FF00","0000FF"],["FF0000","00FF00","0000FF"],["FF0000","FF0000","00FF00"]])
    f_grid2 = make_excel_color_grid(f"{WORK}/grid2.xlsx", [["FFFF00","00FF00","00FF00"],["FFFF00","FFFF00","00FF00"]], values=[["A1","B1","C1"],["A2","B2","C2"]])
    f_grid3 = make_excel_color_grid(f"{WORK}/grid3.xlsx", [["00B050","FFFFFF","00B050"],["00B050","00B050","FFFFFF"],["FFFFFF","00B050","FFFFFF"]], values=[[10,5,20],[15,25,3],[7,30,2]])
    f_styled1 = make_excel_styled_table(f"{WORK}/styled1.xlsx", ["Item","Price"], [["Widget",100],["Gadget",250],["Special",400],["Other",50]], bold_rows={1,2}, red_cells={(3,1)})
    f_styled2 = make_excel_styled_table(f"{WORK}/styled2.xlsx", ["Dept","Cost"], [["HR",1200],["R&D",5000],["Sales",3100],["Ops",900]], red_cells={(0,1),(2,1)})

    f_train_csv = f"{WORK}/train.csv"; open(f_train_csv,"w").write("k,v\na,\"1,000\"\nb,\"$250\"\nc,\n")
    f_csv1 = f"{WORK}/sales1.csv"; open(f_csv1,"w").write("item,revenue\nA,\"1,200.50\"\nB,\"$3,000\"\nC,\nD,N/A\nE,500\n")
    f_csv2 = f"{WORK}/sales2.csv"; open(f_csv2,"w").write("dept,amount\nIT,\"$2,500.00\"\nHR,\"1,000\"\nIT,\"500\"\nHR,\"\"\nIT,bad\n")
    f_csv3 = f"{WORK}/prices.csv"; open(f_csv3,"w").write("sku,price,qty\nX,\"1,000\",2\nY,\"$250.5\",4\nZ, ,3\nW,100,N/A\n")
    f_csv4 = f"{WORK}/temps.csv"; open(f_csv4,"w").write("city,temp\nHN, 30.5 \nSG, 33\nDN, NA \nHue,\nHP,28.5\n")
    f_csv5 = f"{WORK}/ledger.csv"; open(f_csv5,"w").write("type,val\nin,\"1,500\"\nout,\"(500)\"\nin,\"2,000\"\nout,\"200\"\n")
    f_csv6 = f"{WORK}/orders.csv"; open(f_csv6,"w").write("date,total\n2025-01-10,\"$1,200\"\n15/01/2025,\"800\"\n2025-02-03,\"500\"\n02/02/2025,\"1,000\"\n")

    f_json1 = f"{WORK}/users1.json"; json.dump([{"name":"An","scores":[8,9,10]},{"name":"Binh","scores":[]},{"name":"Chi","scores":[7,9]},{"name":"Dung"}], open(f_json1,"w"))
    f_json2 = f"{WORK}/inv1.json"; json.dump({"store":"A","items":[{"cat":"book","price":"120"},{"cat":"pen","price":10},{"cat":"book","price":None},{"cat":"book","price":80}]}, open(f_json2,"w"))
    f_json3 = f"{WORK}/events.json"; json.dump([{"id":1,"tags":["ai","ml"]},{"id":2,"tags":["ml"]},{"id":3},{"id":4,"tags":["ai","nlp"]}], open(f_json3,"w"))
    f_json4 = f"{WORK}/dept_emp.json"; json.dump([{"dept":"Eng","sal":2000},{"dept":"Eng","sal":3000},{"dept":"HR","sal":1500},{"dept":"Eng","sal":None},{"dept":"HR","sal":2500}], open(f_json4,"w"))

    TRAIN_TASKS = [
        ("tr_xl_green", "excel_style", "Write a Python function `count_green_cells(file_path)` that reads an .xlsx file and returns the integer count of cells whose solid background fill color ends with '00FF00' (case-insensitive, handle ARGB 8-char hex like 'FF00FF00').", f"assert count_green_cells('{f_train_xl}') == 3"),
        ("tr_csv_sum", "csv_dirty", "Write a Python function `sum_csv_v(file_path)` that sums numeric values in column 'v' of a CSV file, stripping '$', commas, and whitespace, and skipping empty/non-numeric entries. Return a float.", f"assert abs(sum_csv_v('{f_train_csv}') - 1250.0) < 1e-6"),
        ("tr_json_avg", "json_agg", "Write a Python function `safe_avg(records, key)` that takes a list of dicts and returns the float mean of numeric (int/float or numeric string) non-None values for `key`. Return 0.0 if none.", "assert abs(safe_avg([{'x':10},{'x':'20'},{'x':None},{}], 'x') - 15.0) < 1e-6 and safe_avg([{}], 'x') == 0.0"),
        ("tr_xl_red_vals", "excel_style", "Write a Python function `green_cell_sum(file_path)` that returns the float sum of numeric values in cells whose solid background fill RGB ends with '00FF00' (case-insensitive).", f"assert abs(green_cell_sum('{f_train_xl}') - 8.0) < 1e-6"),
    ]

    TEST_TASKS = [
        ("te_xl1_count_green", "excel_style", "Write a Python function `count_green(file_path)` that opens an .xlsx file and returns the integer count of cells whose fill foreground color is green (RGB hex ending with '00FF00', case-insensitive).", f"assert count_green('{f_grid1}') == 4"),
        ("te_xl2_yellow_coords", "excel_style", "Write a Python function `yellow_values(file_path)` that opens an .xlsx file and returns a sorted list of non-empty cell values in cells with yellow background fill (RGB ending with 'FFFF00', case-insensitive).", f"assert yellow_values('{f_grid2}') == ['A1', 'A2', 'B2']"),
        ("te_xl3_sum_green", "excel_style", "Write a Python function `sum_dark_green(file_path)` that opens an .xlsx file and returns the sum of numeric values inside cells whose background fill RGB ends with '00B050' (case-insensitive).", f"assert sum_dark_green('{f_grid3}') == 100"),
        ("te_xl4_bold_sum", "excel_style", "Write a Python function `sum_bold_rows(file_path)` that opens an .xlsx file where row 1 is a header ('Item', 'Price') and returns the sum of column B ('Price') for data rows (row >= 2) where the 'Item' cell font is bold.", f"assert sum_bold_rows('{f_styled1}') == 650"),
        ("te_xl5_red_depts", "excel_style", "Write a Python function `red_highlighted_depts(file_path)` that opens an .xlsx file with header ('Dept', 'Cost') and returns a sorted list of 'Dept' names (column A) whose 'Cost' cell (column B) has a red background fill (RGB ending with 'FF0000', case-insensitive).", f"assert red_highlighted_depts('{f_styled2}') == ['HR', 'Sales']"),
        ("te_csv1_rev", "csv_dirty", "Write a Python function `total_revenue(file_path)` that reads a CSV with columns 'item','revenue' and sums valid numeric revenues after stripping '$', commas, and spaces (ignore blank/'N/A'). Return float.", f"assert abs(total_revenue('{f_csv1}') - 4700.5) < 1e-6"),
        ("te_csv2_dept", "csv_dirty", "Write a Python function `sum_by_dept(file_path)` that reads a CSV with columns 'dept','amount' and returns a dict mapping each dept to its float total (clean '$', commas, spaces; ignore empty/non-numeric).", f"r = sum_by_dept('{f_csv2}'); assert abs(r['IT'] - 3000.0) < 1e-6 and abs(r['HR'] - 1000.0) < 1e-6"),
        ("te_csv3_ext", "csv_dirty", "Write a Python function `inventory_value(file_path)` that reads a CSV with columns 'sku','price','qty' and returns sum(price * qty) as float for rows where BOTH price and qty are valid numbers after cleaning '$', commas, spaces.", f"assert abs(inventory_value('{f_csv3}') - 3002.0) < 1e-6"),
        ("te_csv4_temp", "csv_dirty", "Write a Python function `mean_temp(file_path)` that reads a CSV with columns 'city','temp' and returns the float mean of valid numeric temperatures (skip blanks, 'NA', whitespace).", f"assert abs(mean_temp('{f_csv4}') - (30.5+33+28.5)/3) < 1e-6"),
        ("te_csv5_ledger", "csv_dirty", "Write a Python function `net_balance(file_path)` that reads a CSV with columns 'type','val' ('in' adds, 'out' subtracts). Clean commas and treat parenthesized values like '(500)' as positive magnitude for 'out'. Specifically: net = sum(abs(in)) - sum(abs(out)). Return float.", f"assert abs(net_balance('{f_csv5}') - 2800.0) < 1e-6"),
        ("te_csv6_feb", "csv_dirty", "Write a Python function `total_by_month(file_path)` that reads a CSV with columns 'date' (mixed 'YYYY-MM-DD' and 'DD/MM/YYYY') and 'total' (dirty currency strings) and returns a dict mapping 'YYYY-MM' to float sum.", f"r = total_by_month('{f_csv6}'); assert abs(r['2025-01'] - 2000.0) < 1e-6 and abs(r['2025-02'] - 1500.0) < 1e-6"),
        ("te_json1_top", "json_agg", "Write a Python function `top_scorer(file_path)` that loads a JSON list of user dicts (some may lack 'scores' or have empty lists) and returns the 'name' of the user with the highest mean score.", f"assert top_scorer('{f_json1}') == 'An'"),
        ("te_json2_cat", "json_agg", "Write a Python function `category_total(file_path, category)` that loads a JSON dict with key 'items' (list of dicts with 'cat' and 'price' which may be int, numeric str, or None) and returns the float sum of valid prices matching `category`.", f"assert abs(category_total('{f_json2}', 'book') - 200.0) < 1e-6"),
        ("te_json3_tags", "json_agg", "Write a Python function `tag_counts(file_path)` that loads a JSON list of event dicts (some missing 'tags') and returns a dict counting occurrences of each tag.", f"assert tag_counts('{f_json3}') == {{'ai': 2, 'ml': 2, 'nlp': 1}}"),
        ("te_json4_dept", "json_agg", "Write a Python function `dept_avg_salary(file_path)` that loads a JSON list of employee dicts ('dept','sal', where 'sal' may be None) and returns a dict mapping each dept to float mean of valid salaries.", f"r = dept_avg_salary('{f_json4}'); assert abs(r['Eng'] - 2500.0) < 1e-6 and abs(r['HR'] - 2000.0) < 1e-6"),
    ]

    def extract_code(text):
        m = re.search(r'```(?:python)?\s*(.*?)```', text, re.S | re.I)
        return m.group(1).strip() if m else text.strip()

    def run_sandbox_test(code_str, test_code):
        tf = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=WORK)
        tf.write(code_str + "\n\n" + test_code + "\nprint('__PASS__')\n"); tf.close()
        try:
            proc = subprocess.run([sys.executable, tf.name], capture_output=True, text=True, timeout=6)
            return proc.returncode == 0 and "__PASS__" in proc.stdout, (proc.stderr or proc.stdout).strip()[-400:]
        except subprocess.TimeoutExpired:
            return False, "TimeoutExpired (6s)"
        finally:
            if os.path.exists(tf.name): os.remove(tf.name)

    SYS_TOOL = "You are a Python tool-building agent. Output ONLY valid, complete Python code inside a single ```python ... ``` block. Include all required imports. Do not write example calls or markdown outside the code block."

    def run_tool_task(task, tool_exp="", max_attempts=3):
        tid, cat, prompt, test_code = task
        tot_in = tot_out = 0; tot_lat = 0.0; history = []
        for att in range(max_attempts):
            user_msg = (f"Tool Engineering Experience (follow strictly):\n{tool_exp}\n\n" if tool_exp else "") + f"Task:\n{prompt}"
            if history:
                prev_code, prev_err = history[-1]
                user_msg += f"\n\nYour previous attempt failed sandbox testing:\n```python\n{prev_code[:900]}\n```\nError:\n{prev_err}\nFix the bug and output complete corrected code."
            txt, itok, otok, dt = llm_generate([{"role": "system", "content": SYS_TOOL}, {"role": "user", "content": user_msg}], max_new_tokens=320)
            tot_in += itok; tot_out += otok; tot_lat += dt
            code = extract_code(txt)
            ok, err = run_sandbox_test(code, test_code)
            history.append((code, err))
            if ok:
                return {"id": tid, "cat": cat, "first_pass": att == 0, "passed": True, "repair_iters": att, "tot_tok": tot_in+tot_out, "lat": tot_lat}
        return {"id": tid, "cat": cat, "first_pass": False, "passed": False, "repair_iters": max_attempts - 1, "tot_tok": tot_in+tot_out, "lat": tot_lat}

    train_tool_res = [run_tool_task(tk, tool_exp="") for tk in TRAIN_TASKS]
    notes = "\n".join(f"- Task {r['id']} ({r['cat']}): first_pass={r['first_pass']}, passed={r['passed']}" for r in train_tool_res)
    tool_exp_text, _, _, _ = llm_generate([
        {"role": "system", "content": "Distill 4 concise, reusable Python coding rules (bullet points) for parsing Excel cell styles/colors, dirty CSV currency/date strings, and nested JSON with missing values."},
        {"role": "user", "content": f"Train outcomes:\n{notes}\nKey library reminder: openpyxl reads cell.fill.fgColor.rgb (ARGB hex, take last 6 chars) and cell.font.bold; pandas drops colors/styles. Strip '$', ',', spaces, '()' before float(). Check None/missing keys in JSON.\nWrite 4 crisp bullet rules:"},
    ], max_new_tokens=160)
    print("Distilled Tool Experience:\n", tool_exp_text)

    res_no_exp = [run_tool_task(tk, tool_exp="") for tk in TEST_TASKS]
    res_with_exp = [run_tool_task(tk, tool_exp=tool_exp_text) for tk in TEST_TASKS]

    for name, res in [("w/o Tool Experience", res_no_exp), ("w/ Tool Experience", res_with_exp)]:
        print(f"\n=== {name} ===")
        print(f"Overall: FP={sum(r['first_pass'] for r in res)}/{len(res)} | Pass@3={sum(r['passed'] for r in res)}/{len(res)} | AvgRep={sum(r['repair_iters'] for r in res)/len(res):.2f}")
        for c in ["excel_style", "csv_dirty", "json_agg"]:
            sub = [r for r in res if r["cat"] == c]
            print(f"  {c:12s}: FP={sum(r['first_pass'] for r in sub)}/{len(sub)} | AvgRep={sum(r['repair_iters'] for r in sub)/len(sub):.2f}")

    # ==================================================================
    # Lưu kết quả đo ra thư mục results/
    suite1_out = {
        "model": MODEL_ID,
        "dtype": "bfloat16",
        "dataset": "hotpotqa/hotpot_qa (distractor, validation)",
        "seed": SEED,
        "n_train": len(train_items),
        "n_test": len(test_items),
        "train_summary": {
            "baseline": summarize_qa(train_base, "Train Baseline"),
            "reflexion_le2": summarize_qa(train_refl, "Train Reflexion (<=2)"),
        },
        "test_results": [
            summarize_qa(test_base, "Baseline (CoT)"),
            summarize_qa(test_refl, "Reflexion (<=3 trials)"),
            summarize_qa(test_expel, "ExpeL-lite (R0, k=2)"),
            summarize_qa(test_sft_noret, "EvolveR-SFT-lite (no ret)"),
            summarize_qa(test_sft_ret, "EvolveR-SFT-lite (+ret k=3)"),
        ],
    }
    with open(os.path.join(RESULTS_DIR, "suite1_hotpotqa_results.json"), "w", encoding="utf-8") as f:
        json.dump(suite1_out, f, indent=2, ensure_ascii=False)

    def summarize_tools(res, label):
        by_cat = {}
        for c in ["excel_style", "csv_dirty", "json_agg"]:
            sub = [r for r in res if r["cat"] == c]
            fp = sum(r["first_pass"] for r in sub)
            p3 = sum(r["passed"] for r in sub)
            by_cat[c] = {
                "n": len(sub),
                "fp_count": fp,
                "fp_pct": round(100 * fp / len(sub), 2),
                "pass3_count": p3,
                "pass3_pct": round(100 * p3 / len(sub), 2),
                "avg_rep": round(sum(r["repair_iters"] for r in sub) / len(sub), 2),
            }
        fp_all = sum(r["first_pass"] for r in res)
        p3_all = sum(r["passed"] for r in res)
        return {
            "condition": label,
            "n": len(res),
            "first_pass_count": fp_all,
            "first_pass_pct": round(100 * fp_all / len(res), 2),
            "pass3_count": p3_all,
            "pass3_pct": round(100 * p3_all / len(res), 2),
            "avg_repair_iters": round(sum(r["repair_iters"] for r in res) / len(res), 2),
            "by_cat": by_cat,
        }

    suite2_out = {
        "model": MODEL_ID,
        "dtype": "bfloat16",
        "n_train": len(TRAIN_TASKS),
        "n_test": len(TEST_TASKS),
        "distilled_tool_experience_raw": tool_exp_text,
        "no_exp_summary": summarize_tools(res_no_exp, "w/o Tool Experience"),
        "with_exp_summary": summarize_tools(res_with_exp, "w/ Tool Experience"),
    }
    with open(os.path.join(RESULTS_DIR, "suite2_tools_results.json"), "w", encoding="utf-8") as f:
        json.dump(suite2_out, f, indent=2, ensure_ascii=False)

    print("Saved JSON results to", RESULTS_DIR)


if __name__ == "__main__":
    main()
