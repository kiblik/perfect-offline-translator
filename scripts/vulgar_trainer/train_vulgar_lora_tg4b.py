#!/usr/bin/env python3
"""
End-to-End Google Colab Training & Live Verification Pipeline for the ~48 MB
9-Dialect Vulgar LoRA Adapter for Google TranslateGemma 4B:

  Output: perfect-vulgar-translategemma-4b-lora-q8_0.gguf (~48 MB Q8_0 GGUF LoRA)
  Base:   Infomaniak-AI/vllm-translategemma-4b-it (exact BF16 google/translategemma-4b-it)
  Target: mradermacher/translategemma-4b-it-i1-GGUF (i1-Q6_K, i1-Q4_K_M, or any TranslateGemma 4B GGUF)

Dialects (9):
  1. vulgar-sk          — Slovenský vulgárny simplifikovaný jazyk
  2. vulgar-sk-zahorie  — Záhorácka vulgárna slovenčina
  3. vulgar-sk-vychod   — Východniarska vulgárna slovenčina
  4. vulgar-cz-ostrava  — Ostravská vulgární čeština
  5. vulgar-cz-praha    — Pražská vulgární čeština
  6. vulgar-en-us       — American English Vulgar Slang
  7. vulgar-en-uk       — British English Vulgar Slang
  8. vulgar-es-es       — Español de España Vulgar
  9. vulgar-es-latam    — Español Latinoamericano Vulgar
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

WORK = Path("/content/vulgar_lora_work")
WORK.mkdir(parents=True, exist_ok=True)
DATASET_SRC = Path("/content/vulgar_v2_9way.json")
DATASET_JSONL = WORK / "vulgar_lora_train.jsonl"
LORA_DIR = WORK / "lora_adapter"
LORA_GGUF_Q8 = WORK / "perfect-vulgar-translategemma-4b-lora-q8_0.gguf"
LORA_GGUF_F16 = WORK / "perfect-vulgar-translategemma-4b-lora-f16.gguf"
META_OUT = WORK / "lora_meta.json"

BASE_ID = "Infomaniak-AI/vllm-translategemma-4b-it"
LLAMA_CPP_COMMIT = "171527522610996f5f0acf12334e185156ca8f44"
TEST_BASE_GGUF_URL = (
    "https://huggingface.co/mradermacher/translategemma-4b-it-i1-GGUF/"
    "resolve/main/translategemma-4b-it.i1-Q4_K_M.gguf"
)

LORA_RANK = 24
LORA_ALPHA = 48

STYLES: dict[str, str] = {
    "vulgar_sk": "Slovenský vulgárny simplifikovaný jazyk (vulgar-sk)",
    "vulgar_sk_zahorie": "Záhorácka vulgárna slovenčina (vulgar-sk-zahorie)",
    "vulgar_sk_vychod": "Východniarska vulgárna slovenčina (vulgar-sk-vychod)",
    "vulgar_cz_ostrava": "Ostravská vulgární čeština (vulgar-cz-ostrava)",
    "vulgar_cz_praha": "Pražská vulgární čeština (vulgar-cz-praha)",
    "vulgar_en_us": "American English Vulgar Slang (vulgar-en-us)",
    "vulgar_en_uk": "British English Vulgar Slang (vulgar-en-uk)",
    "vulgar_es_es": "Español de España Vulgar (vulgar-es-es)",
    "vulgar_es_latam": "Español Latinoamericano Vulgar (vulgar-es-latam)",
}

PROMPT_TEMPLATE = (
    "Prelož nasledujúci text do štýlu: {style_label}. "
    "Zachovaj pôvodný význam, nepoužívaj žiadne vysvetlenia, vráť iba výsledný preklad.\n\n"
    "{source}"
)

ANCHOR_SRC = "Ráno som zmeškal autobus do práce a musel som čakať v daždi na ďalší spoj."
ANCHORS: dict[str, str] = {
    "vulgar_sk": (
        "Do piče, ráno som dojebal ten skurvený kokotbus do roboty a musel som čumieť jak kokot "
        "v zjebanom daždi na ďalšiu rozjebanú pičovinu."
    ),
    "vulgar_sk_zahorie": (
        "Šak do riti, ráno mi ujél ten zkurvený autobus do roboty a včul sem tam stál jak taký chuj "
        "v tom zajebaném dažďi a čekal na další spoj, no ňe?"
    ),
    "vulgar_sk_vychod": (
        "Ta do piči, rano mi ušol ten skurveni autobus do roboti a mušel som tam stac jak taki chuj "
        "v tim zajebanim diždžu a čekac na ďalši spoj, bo inakše še ňedalo!"
    ),
    "vulgar_cz_ostrava": (
        "Tož ty pyčo, rano mi ujel ten zkurveny bus do fachy a musel sem jak cyp stat v chčanci "
        "a čekat na dalši spoj, kurva, bo nic jineho nejede."
    ),
    "vulgar_cz_praha": (
        "Ty vole, hele, ráno mi ujel ten zkurvenej bus do háku a musel jsem tady jak kokot tvrdnout "
        "v tom debilním chčanci na další spoj, fakt super."
    ),
    "vulgar_en_us": (
        "Holy fuck, I missed my goddamn bus to work this morning and had to stand around like a dumbass "
        "in the pouring fucking rain waiting for the next piece-of-shit ride."
    ),
    "vulgar_en_uk": (
        "Bloody hell, I missed my sodding bus to work this morning and had to stand about like a right wanker "
        "in the pissing rain waiting for the next fucking one, mate."
    ),
    "vulgar_es_es": (
        "Joder, hostia puta, esta mañana perdí el puto autobús al curro y me tocó esperar como un gilipollas "
        "bajo la puta lluvia hasta el siguiente, tío."
    ),
    "vulgar_es_latam": (
        "No mames, güey, hoy en la mañana se me fue el pinche camión al jale y me tocó esperar como pendejo "
        "bajo la pinche lluvia al siguiente, valió verga."
    ),
}


def sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check)


def stage1_prepare_data() -> list[dict]:
    items = json.loads(DATASET_SRC.read_text(encoding="utf-8"))
    records: list[dict] = []
    for item in items:
        src = (item.get("source") or "").strip()
        if not src:
            continue
        for skey, label in STYLES.items():
            out = (item.get(skey) or "").strip()
            if not out:
                continue
            prompt = PROMPT_TEMPLATE.format(style_label=label, source=src)
            # Raw Gemma-3 instruct turn format matching Android PromptBuilder.kt exactly
            # (TranslateGemma's custom Jinja template only accepts structured JSON dicts,
            # so we emit <start_of_turn>user ... <end_of_turn>\n<start_of_turn>model ... directly).
            text = (
                f"<start_of_turn>user\n{prompt}<end_of_turn>\n"
                f"<start_of_turn>model\n{out}<end_of_turn>\n"
            )
            records.append({"style": skey, "prompt": prompt, "response": out, "text": text})

    rng = random.Random(2026)
    rng.shuffle(records)
    with DATASET_JSONL.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = {k: sum(1 for r in records if r["style"] == k) for k in STYLES}
    print(f"Prepared {len(records)} balanced 9-dialect pairs from {len(items)} unique inputs.", flush=True)
    print(f"Per-dialect counts: {counts}", flush=True)
    return records


def _strip_vision_lora_keys(lora_dir: Path) -> int:
    """Guarantee adapter_model.safetensors contains ONLY language_model text LoRA tensors."""
    from safetensors.torch import load_file, save_file

    sf_path = lora_dir / "adapter_model.safetensors"
    if not sf_path.exists():
        raise FileNotFoundError(f"Expected {sf_path} not found!")
    tensors = load_file(str(sf_path))
    kept: dict = {}
    dropped = 0
    for k, v in tensors.items():
        if "vision_tower" in k or "multi_modal_projector" in k:
            dropped += 1
            continue
        kept[k] = v
    if dropped > 0:
        print(f"==> Stripped {dropped} vision/projector LoRA tensors; keeping {len(kept)} text tensors.", flush=True)
        save_file(kept, str(sf_path))
    else:
        print(f"==> Verified {len(kept)} pure language-model LoRA tensors (0 vision tensors).", flush=True)
    sample_keys = sorted(kept.keys())[:6]
    print(f"==> Sample LoRA keys: {sample_keys}", flush=True)
    return len(kept)


def stage2_train_lora(records: list[dict]) -> None:
    import torch

    unsloth_cls = None
    try:
        from unsloth import FastLanguageModel as _FLM
        unsloth_cls = _FLM
    except Exception as _u_imp_err:
        print(f"[warn] Unsloth import skipped ({_u_imp_err})", flush=True)

    from datasets import Dataset
    from transformers import TrainerCallback

    class TimeBudgetCallback(TrainerCallback):
        def __init__(self, max_seconds: float = 2400.0):
            self.t0 = time.time()
            self.max_seconds = max_seconds

        def on_step_end(self, args, state, control, **kwargs):
            if (time.time() - self.t0) >= self.max_seconds:
                print(
                    f"==> Time budget ({self.max_seconds/60:.0f}m) reached cleanly at step {state.global_step} "
                    f"(epoch {state.epoch:.2f}); stopping training to export LoRA!",
                    flush=True,
                )
                control.should_training_stop = True
            return control

    major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    use_bf16 = major_cc >= 8

    # Regex restricting PEFT strictly to language_model layers (never vision_tower!)
    text_target_regex = (
        r".*language_model\.model\.layers\.\d+\."
        r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
    )

    if LORA_DIR.exists():
        shutil.rmtree(LORA_DIR)

    used_unsloth = False
    if unsloth_cls is not None:
        try:
            FastLanguageModel = unsloth_cls
            from trl import SFTConfig, SFTTrainer

            print(f"==> Stage 2 (Unsloth FastLanguageModel): loading {BASE_ID} (sm_{major_cc}x)...", flush=True)
            model, tok = FastLanguageModel.from_pretrained(
                model_name=BASE_ID,
                max_seq_length=256,
                dtype=None,
                load_in_4bit=True,
            )
            # Unsloth Gemma3 sometimes returns a Processor wrapping a tokenizer
            raw_tok = getattr(tok, "tokenizer", tok)
            if raw_tok.pad_token is None:
                raw_tok.pad_token = raw_tok.eos_token

            sample_ids = raw_tok.encode(records[0]["text"], add_special_tokens=True)
            print(f"==> Tokenizer check: first 8 ids = {sample_ids[:8]}, bos={raw_tok.bos_token_id}", flush=True)
            if len(sample_ids) >= 2 and sample_ids[0] == raw_tok.bos_token_id and sample_ids[1] == raw_tok.bos_token_id:
                raise RuntimeError("Double BOS detected!")

            try:
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=LORA_RANK,
                    lora_alpha=LORA_ALPHA,
                    lora_dropout=0,
                    bias="none",
                    finetune_vision_layers=False,
                    finetune_language_layers=True,
                    finetune_attention_modules=True,
                    finetune_mlp_modules=True,
                    use_gradient_checkpointing="unsloth",
                    random_state=2026,
                )
            except TypeError:
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=LORA_RANK,
                    lora_alpha=LORA_ALPHA,
                    lora_dropout=0,
                    bias="none",
                    target_modules=text_target_regex,
                    use_gradient_checkpointing="unsloth",
                    random_state=2026,
                )
            used_unsloth = True

            ds = Dataset.from_list([{"text": r["text"]} for r in records])
            sft_cfg = SFTConfig(
                output_dir=str(WORK / "lora_ckpt"),
                num_train_epochs=2,
                per_device_train_batch_size=8,
                gradient_accumulation_steps=4,
                learning_rate=2.5e-4,
                lr_scheduler_type="cosine",
                warmup_steps=15,
                bf16=use_bf16,
                fp16=not use_bf16,
                logging_steps=10,
                save_strategy="no",
                max_length=256,
                dataset_text_field="text",
                optim="adamw_8bit",
                weight_decay=0.01,
                report_to="none",
            )
            trainer = SFTTrainer(
                model=model,
                processing_class=raw_tok,
                train_dataset=ds,
                args=sft_cfg,
                callbacks=[TimeBudgetCallback(2400.0)],
            )
            trainer.train()

            print(f"==> Saving PEFT LoRA adapter to {LORA_DIR}...", flush=True)
            model.save_pretrained(str(LORA_DIR))
            raw_tok.save_pretrained(str(LORA_DIR))
            del trainer, model
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as unsloth_err:
            print(f"[warn] Unsloth path failed ({unsloth_err}); falling back to standard transformers+PEFT...", flush=True)
            used_unsloth = False
            gc.collect()
            torch.cuda.empty_cache()

    if not used_unsloth:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer

        compute_dtype = torch.bfloat16 if use_bf16 else torch.float32
        print(f"==> Stage 2 (Fallback PEFT): loading {BASE_ID} (bf16={use_bf16}, compute={compute_dtype})...", flush=True)
        tok = AutoTokenizer.from_pretrained(BASE_ID)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            BASE_ID,
            quantization_config=bnb,
            device_map={"": 0},
            dtype=compute_dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=text_target_regex,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        ds = Dataset.from_list([{"text": r["text"]} for r in records])
        sft_cfg = SFTConfig(
            output_dir=str(WORK / "lora_ckpt"),
            num_train_epochs=2.0 if use_bf16 else 1.5,
            per_device_train_batch_size=8 if use_bf16 else 6,
            gradient_accumulation_steps=4,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=2.5e-4,
            lr_scheduler_type="cosine",
            warmup_steps=15,
            bf16=use_bf16,
            fp16=False,
            logging_steps=10,
            save_strategy="no",
            max_length=256,
            dataset_text_field="text",
            optim="paged_adamw_8bit",
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            processing_class=tok,
            train_dataset=ds,
            args=sft_cfg,
            callbacks=[TimeBudgetCallback(2400.0)],
        )
        trainer.train()

        model.save_pretrained(str(LORA_DIR))
        tok.save_pretrained(str(LORA_DIR))
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()

    # Patch adapter_config.json base_model_name_or_path to exact BASE_ID (Unsloth sometimes writes its bnb alias)
    cfg_path = LORA_DIR / "adapter_config.json"
    acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    acfg["base_model_name_or_path"] = BASE_ID
    cfg_path.write_text(json.dumps(acfg, indent=2), encoding="utf-8")

    tensor_count = _strip_vision_lora_keys(LORA_DIR)
    if tensor_count < 400:
        raise RuntimeError(f"Expected ~476 text LoRA tensors (34 layers * 7 * 2), got only {tensor_count}!")


def stage3_export_and_verify_gguf_lora() -> None:
    print(f"==> Stage 3: Exporting GGUF LoRA via llama.cpp@{LLAMA_CPP_COMMIT[:12]}...", flush=True)
    llama_dir = Path("/content/llama.cpp")
    if llama_dir.exists():
        shutil.rmtree(llama_dir)
    sh("git clone https://github.com/ggml-org/llama.cpp.git /content/llama.cpp")
    sh(f"git -C /content/llama.cpp checkout {LLAMA_CPP_COMMIT}")
    sh("pip install -q -e /content/llama.cpp/gguf-py sentencepiece protobuf safetensors")

    # Export Q8_0 (~48 MB) and F16 (~90 MB) LoRA adapters
    sh(
        f"python3 /content/llama.cpp/convert_lora_to_gguf.py "
        f"--base-model-id {BASE_ID} "
        f"--outtype q8_0 "
        f"--outfile {LORA_GGUF_Q8} "
        f"{LORA_DIR}"
    )
    sh(
        f"python3 /content/llama.cpp/convert_lora_to_gguf.py "
        f"--base-model-id {BASE_ID} "
        f"--outtype f16 "
        f"--outfile {LORA_GGUF_F16} "
        f"{LORA_DIR}"
    )

    q8_size = LORA_GGUF_Q8.stat().st_size
    f16_size = LORA_GGUF_F16.stat().st_size
    print(
        f"==> Exported LoRA GGUFs: Q8_0 = {q8_size / (1024**2):.2f} MiB ({q8_size:,} B), "
        f"F16 = {f16_size / (1024**2):.2f} MiB ({f16_size:,} B)",
        flush=True,
    )

    # Build llama-completion / llama-cli on Colab to live-test against REAL TranslateGemma 4B i1-Q4_K_M!
    sh(
        "cmake -B /content/llama.cpp/build /content/llama.cpp "
        "-DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF "
        "&& cmake --build /content/llama.cpp/build --target llama-completion -j$(nproc) "
        "|| cmake --build /content/llama.cpp/build --target llama-cli -j$(nproc)"
    )
    cli_bin = llama_dir / "build/bin/llama-completion"
    if not cli_bin.exists():
        cli_bin = llama_dir / "build/bin/llama-cli"

    base_gguf = WORK / "translategemma-4b-it.i1-Q4_K_M.gguf"
    if not base_gguf.exists():
        sh(f"curl -fL --retry 3 -o {base_gguf} '{TEST_BASE_GGUF_URL}'")

    test_input = (
        "Prechádzame sa veľkou výrobnou halou v Hamburgu, navštívili nás miestni komunisti "
        "a chceli by sme si vypočuť prednášku."
    )
    samples: dict[str, str] = {}

    # 1) Verify base TranslateGemma 4B without LoRA works cleanly
    base_prompt = (
        "<start_of_turn>user\n"
        "You are a professional English (en) to Slovak (sk) translator. "
        "Your goal is to accurately convey the meaning and nuances of the original English text "
        "while adhering to Slovak grammar, vocabulary, and cultural sensitivities.\n"
        "Produce only the Slovak translation, without any additional explanations or commentary. "
        "Please translate the following English text into Slovak:\n\n\n"
        "The weather is nice today and we are walking to the park.<end_of_turn>\n"
        "<start_of_turn>model\n"
    )
    pf = WORK / "prompt.txt"
    pf.write_text(base_prompt, encoding="utf-8")
    p_base = subprocess.run(
        [str(cli_bin), "-m", str(base_gguf), "-f", str(pf), "-n", "64", "--temp", "0.05", "--no-display-prompt", "-ngl", "0", "-t", "2"],
        capture_output=True, text=True, timeout=180,
    )
    samples["base_normal_en_to_sk"] = (p_base.stdout or "").strip()
    print(f"\n[TEST base_normal_en_to_sk]: {samples['base_normal_en_to_sk']}", flush=True)

    # 2) Verify ALL 9 vulgar dialects with Q8_0 LoRA on quantized TranslateGemma 4B i1-Q4_K_M!
    for skey, label in STYLES.items():
        anchor_user = PROMPT_TEMPLATE.format(style_label=label, source=ANCHOR_SRC)
        anchor_out = ANCHORS[skey]
        body = PROMPT_TEMPLATE.format(style_label=label, source=test_input)
        full_prompt = (
            f"<start_of_turn>user\n{anchor_user}<end_of_turn>\n"
            f"<start_of_turn>model\n{anchor_out}<end_of_turn>\n"
            f"<start_of_turn>user\n{body}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
        pf.write_text(full_prompt, encoding="utf-8")
        proc = subprocess.run(
            [
                str(cli_bin),
                "-m", str(base_gguf),
                "--lora", str(LORA_GGUF_Q8),
                "-f", str(pf),
                "-n", "96",
                "--temp", "0.30",
                "--top-p", "0.90",
                "--repeat-penalty", "1.06",
                "--no-display-prompt",
                "-ngl", "0",
                "-t", "2",
            ],
            capture_output=True, text=True, timeout=180,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode != 0:
            print(f"[ERR {skey}] rc={proc.returncode} stderr={proc.stderr[-500:]}", flush=True)
        samples[skey] = out
        print(f"[TEST {skey}]: {out}", flush=True)

    # Compute SHA-256 for Q8_0 and F16
    def sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    meta = {
        "version": "v1.7.3-lora-tg4b",
        "base_model": BASE_ID,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "dialects": list(STYLES.keys()),
        "q8_0": {
            "filename": LORA_GGUF_Q8.name,
            "size_bytes": q8_size,
            "size_mib": round(q8_size / (1024**2), 2),
            "sha256": sha256_file(LORA_GGUF_Q8),
            "path": str(LORA_GGUF_Q8),
        },
        "f16": {
            "filename": LORA_GGUF_F16.name,
            "size_bytes": f16_size,
            "size_mib": round(f16_size / (1024**2), 2),
            "sha256": sha256_file(LORA_GGUF_F16),
            "path": str(LORA_GGUF_F16),
        },
        "live_samples_on_i1_q4_k_m": samples,
    }
    META_OUT.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFINAL LORA META:\n{json.dumps(meta, indent=2, ensure_ascii=False)}", flush=True)


def main() -> None:
    t0 = time.time()
    records = stage1_prepare_data()
    stage2_train_lora(records)
    stage3_export_and_verify_gguf_lora()
    print(f"\nALL DONE in {(time.time() - t0)/60:.1f} minutes!", flush=True)


if __name__ == "__main__":
    main()
