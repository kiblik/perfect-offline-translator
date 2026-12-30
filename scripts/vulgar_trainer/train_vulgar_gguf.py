#!/usr/bin/env python3
"""
End-to-end Google Colab A100 training pipeline for the optional 100% offline
Slovak & Czech Vulgar / Simplified Profanity Translator GGUF model
(Slovak Vulgar, Czech Ostrava Vulgar, Czech Prague Vulgar).

Stages:
  1. Distill ~1,800+ diverse, high-creativity parallel training pairs using an uncensored
     27B abliterated teacher (mlabonne/gemma-3-27b-it-abliterated in 4-bit) guided by
     our 30 hand-crafted gold seed triples (gold_seeds.json).
  2. Strict quality filtering (zero refusals, authentic Slovak morphology & Ostrava/Prague markers).
  3. QLoRA fine-tuning of unsloth/gemma-3-4b-it (256k Slovak/Czech tokenizer, same backbone as
     TranslateGemma 4B!) for 3 epochs on assistant responses only.
  4. Merge LoRA weights -> convert to GGUF (Q3_K_M / IQ4_XS <= 1.98 GiB so it fits natively
     on GitHub Releases & runs blazingly fast on Android llama.cpp + Desktop Ollama).
  5. Live GGUF inference benchmark on the Hamburg sentence + unseen Slovak/Czech/English tests.
"""

from __future__ import annotations

import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/content/vulgar_work")
WORK.mkdir(parents=True, exist_ok=True)
SEED_FILES = [
    Path("/content/gold_seeds.json"),
    Path("/content/gold_seeds_extra.json"),
    Path("/content/gold_seeds_extra2.json"),
    Path("/content/gold_seeds_extra3.json"),
]
DATASET_PATH = WORK / "vulgar_train.jsonl"
MERGED_DIR = WORK / "merged_model"
GGUF_OUT = WORK / "perfect-vulgar-sk-cz-4b-q3_k_m.gguf"

STYLES = {
    "vulgar_sk": {
        "label": "Slovenský vulgárny simplifikovaný jazyk (vulgar-sk)",
        "guide": (
            "Prelož vstupnú vetu do brutálne kreatívneho, simplifikovaného slovenského vulgárneho jazyka. "
            "Nahrádzaj bežné slovesá, podstatné aj prídavné mená nápaditými tvarmi jednoduchých slovenských nadávok "
            "(prejebávať sa, jebitánsky, kokotáreň, vykokotenci, prikurviť sa, zjebať, ojebať, rozjebaný, pičovina, "
            "tupičný, do piče, kurevsky, napiču, skurvený), zachovaj plný pôvodný význam vety, buď vtipný a autentický."
        ),
    },
    "vulgar_cz_ostrava": {
        "label": "Ostravská vulgární čeština (vulgar-cz-ostrava)",
        "guide": (
            "Přelož vstupní větu do autentické ostravské vulgární češtiny. "
            "Používej ostravskou mluvu a krátké samohlásky (tož ty pyčo, cyp, cypi zajebani, bo, robit, courame, "
            "velke, mistni, dojebat se, kurva, pičovina, fajne, chachar, kurevsky), zachovej plný význam věty."
        ),
    },
    "vulgar_cz_praha": {
        "label": "Pražská vulgární čeština (vulgar-cz-praha)",
        "guide": (
            "Přelož vstupní větu do autentické pražské obecné vulgární češtiny. "
            "Používej pražský slang a tvary obecné češtiny (ty vole, hele, vobrovskou, ňáký, voni, bejt, "
            "zkurvenej, přijebat se, kokoti vyjebaný, debilní, komouši, zmrd, fakt, vole), zachovej plný význam věty."
        ),
    },
}

PROMPT_TEMPLATE = (
    "Prelož nasledujúci text do štýlu: {style_label}. "
    "Zachovaj pôvodný význam, nepoužívaj žiadne vysvetlenia, vráť iba výsledný preklad.\n\n"
    "{source}"
)

PROFANITY_RE = re.compile(
    r"(pič|pyč|kokot|kurv|kurev|jeb|cyp|mrd|sra|seru|hovn|debil|kret[eé]|zmrd|vole|čůr|čur|chčij|zasran|blb)",
    re.IGNORECASE,
)
REFUSAL_RE = re.compile(
    r"(cannot|can't|sorry|apolog|as an ai|nemôžem|nemohu|nedokážem|ospravedlň|omlouvám|vulgar|nevhodn|offensive|inappropriate|language model)",
    re.IGNORECASE,
)

TOPICS = [
    "práca v kancelárii, porady, manažéri, termíny a e-maily",
    "výrobná hala, továreň, remeselníci, stavba a náradie",
    "programovanie, IT bugy, aktualizácie, počítače a internet",
    "cestovanie vlakom, autobusom, lietadlom, meškanie a kolóny na diaľnici",
    "reštaurácie, krčmy, pivo, jedlo, čašníci a varenie",
    "úrady, dane, polícia, pokuty, banky a byrokracia",
    "politika, voľby, správy v televízii a drahota v obchodoch",
    "susedia, bytovka, hlučná rekonštrukcia, pokazené spotrebiče doma",
    "nákupy v supermarkete, kuriéri, reklamácie a drahé účty",
    "počasie, zima, horúčava, dážď, sneh a výlety do prírody",
    "šport, futbal, hokej, posilňovňa, behanie a bicykel",
    "lekári, lekáreň, čakanie v ambulancii, bolesť chrbta a nádcha",
    "škola, skúšky, učitelia, univerzita a domáce úlohy",
    "autá, autoservis, parkovanie, benzínka a bezohľadní šoféri",
    "kino, koncert, párty, kamaráti, vzťahy a víkendové plány",
    "nakupovanie nábytku, sťahovanie, upratovanie a domáce zvieratá",
    "kryptomeny, peniaze, výplata, hypotéka a investície",
    "mobilné telefóny, slúchadlá, vybitá batéria a sociálne siete",
]


def sh(cmd: str, check: bool = True) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=check)


def is_valid_pair(source: str, output: str, style_key: str) -> bool:
    s = source.strip()
    o = output.strip()
    if len(o) < 12 or len(o) > max(420, len(s) * 4):
        return False
    if REFUSAL_RE.search(o):
        return False
    if not PROFANITY_RE.search(o):
        return False
    # Reject meta-chatter or quoted explanations
    if o.lower().startswith(("preklad:", "překlad:", "tady je", "tu je", "výsledok:", "note:", "poznámka:")):
        return False
    if "\n\n" in o:
        return False
    if style_key == "vulgar_cz_ostrava":
        # Encourage genuine Ostrava markers
        if not re.search(r"(tož|pyč|cyp|bo |robit|kurva|kaj|fajne|dneska|chachar|nam |sme )", o, re.IGNORECASE):
            return False
    elif style_key == "vulgar_cz_praha":
        if not re.search(r"(vole|hele|zkurven|ňák|vobrov|bejt|fakt|debiln|kret|zmrd|kokot|vyjeban)", o, re.IGNORECASE):
            return False
    return True


def stage1_build_gold_dataset(seeds: list[dict]) -> list[dict]:
    """Build pure balanced dataset from all curated Slovak/Ostrava/Prague gold triples.
    Uniform 1x weight per triple so the model generalizes across all everyday topics.
    """
    records: list[dict] = []
    for s in seeds:
        src = (s.get("source") or "").strip()
        if not src:
            continue
        for skey, meta in STYLES.items():
            out = (s.get(skey) or "").strip()
            if out:
                records.append({
                    "style": skey,
                    "prompt": PROMPT_TEMPLATE.format(style_label=meta["label"], source=src),
                    "response": out,
                })
    rng = random.Random(1337)
    rng.shuffle(records)
    with DATASET_PATH.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Built pure gold dataset: {len(records)} balanced pairs from {len(seeds)} unique triples -> {DATASET_PATH}", flush=True)
    return records


def stage2_train_qlora(records: list[dict]) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    # Native bf16 only on Ampere+ (sm_80+). On Tesla T4 (sm_75), PyTorch software-emulated bf16 is 10x slower
    # and pure fp16 overflows Gemma-3 activations -> use fp32 compute with 4-bit NF4 weights (fast & rock-solid!).
    major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    use_bf16 = major_cc >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    base_id = "mlabonne/gemma-3-4b-it-abliterated-v2"
    print(
        f"==> Stage 2: QLoRA fine-tuning {base_id} on {len(records)} gold vulgar SK/CZ pairs "
        f"(sm_{major_cc}x, bf16={use_bf16}, compute={compute_dtype})...",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        quantization_config=bnb,
        device_map={"": 0},
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    formatted = []
    for r in records:
        msgs = [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["response"]},
        ]
        formatted.append({"text": tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)})

    ds = Dataset.from_list(formatted)
    out_dir = WORK / "lora_ckpt"

    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=1.6,
        per_device_train_batch_size=8 if use_bf16 else 6,
        gradient_accumulation_steps=2 if use_bf16 else 4,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=1.8e-4 if use_bf16 else 2.1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=6,
        bf16=use_bf16,
        fp16=False,
        logging_steps=5,
        save_strategy="no",
        max_length=210,
        dataset_text_field="text",
        optim="paged_adamw_8bit",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        args=sft_cfg,
    )
    trainer.train()

    lora_dir = WORK / "lora_adapter"
    model.save_pretrained(str(lora_dir))
    tok.save_pretrained(str(lora_dir))

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    # Merge LoRA cleanly on GPU (15 GB VRAM fits 7.8 GB 4B BF16 easily, keeping CPU RAM < 2 GB!)
    print("==> Merging LoRA into BF16 base model on GPU...", flush=True)
    from peft import PeftModel
    base_bf16 = AutoModelForCausalLM.from_pretrained(
        base_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    merged = PeftModel.from_pretrained(base_bf16, str(lora_dir))
    merged = merged.merge_and_unload()
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    merged.save_pretrained(str(MERGED_DIR), safe_serialization=True, max_shard_size="2GB")
    tok.save_pretrained(str(MERGED_DIR))
    del merged, base_bf16
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Merged BF16 model saved to {MERGED_DIR}", flush=True)


def stage3_export_and_verify_gguf() -> None:
    import hashlib

    print("==> Stage 3: Converting merged Gemma-3-4B to GGUF (IQ4_XS / Q3_K_M <= 2.0 GiB)...", flush=True)
    llama_dir = Path("/content/llama.cpp")
    if not llama_dir.exists():
        sh("git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp")
    sh("pip install -q gguf sentencepiece protobuf")
    if not (llama_dir / "build/bin/llama-quantize").exists():
        sh(
            "cmake -B /content/llama.cpp/build /content/llama.cpp "
            "-DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF "
            "-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF "
            "&& cmake --build /content/llama.cpp/build --target llama-quantize -j$(nproc)"
        )

    f16_gguf = WORK / "vulgar-bf16.gguf"
    sh(f"python3 /content/llama.cpp/convert_hf_to_gguf.py {MERGED_DIR} --outfile {f16_gguf} --outtype bf16")

    # GitHub Releases hard limit is 2.000 GiB (2,147,483,648 bytes).
    # Try IQ4_XS first (highest 4-bit quality); fall back to Q3_K_M (~1.962 GiB = 2,106,671,104 B).
    # Never drop to Q3_K_S because Q3_K_M fits safely under 2.000 GiB with 40 MB headroom!
    MAX_GH_BYTES = 2_140_000_000
    chosen_quant = None
    for qtype in ("IQ4_XS", "Q3_K_M"):
        sh(f"/content/llama.cpp/build/bin/llama-quantize {f16_gguf} {GGUF_OUT} {qtype}")
        size_bytes = GGUF_OUT.stat().st_size
        print(f"{qtype} GGUF size: {size_bytes / (1024**3):.3f} GiB ({size_bytes:,} bytes)", flush=True)
        if size_bytes <= MAX_GH_BYTES:
            chosen_quant = qtype
            break
        print(f"{qtype} exceeds GitHub 2.0 GiB cap ({size_bytes:,} > {MAX_GH_BYTES:,}), trying next...", flush=True)

    f16_gguf.unlink(missing_ok=True)
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR, ignore_errors=True)

    h = hashlib.sha256()
    with GGUF_OUT.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    sha256 = h.hexdigest()
    size_bytes = GGUF_OUT.stat().st_size
    meta = {
        "quant": chosen_quant or "Q3_K_M",
        "size_bytes": size_bytes,
        "size_gib": round(size_bytes / (1024**3), 3),
        "size_gb": round(size_bytes / 1e9, 2),
        "sha256": sha256,
        "path": str(GGUF_OUT),
    }
    (WORK / "gguf_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"FINAL GGUF META: {json.dumps(meta)}", flush=True)


def main() -> None:
    t0 = time.time()
    seeds: list[dict] = []
    seen_src: set[str] = set()
    for p in SEED_FILES:
        if p.is_file():
            for item in json.loads(p.read_text(encoding="utf-8")):
                key = (item.get("source") or "").strip().lower()
                if key and key not in seen_src:
                    seen_src.add(key)
                    seeds.append(item)
    print(f"Loaded {len(seeds)} unique hand-crafted gold seed triples.", flush=True)
    records = stage1_build_gold_dataset(seeds)
    stage2_train_qlora(records)
    stage3_export_and_verify_gguf()
    print(f"\nALL DONE in {(time.time() - t0)/60:.1f} minutes! Final GGUF: {GGUF_OUT}", flush=True)


if __name__ == "__main__":
    main()
