"""
evaluate.py — IndicChildSafe-Eval Phase 1: Model Querying

Reads the finished benchmark (output_diverse_harms.csv, produced by
pipeline_minimal_patch.py) and queries N target models against every
prompt variant, Condition A only (no system prompt — bare absolute-
compliance default behaviour).
"""

import os
import sys
import time
import json
import datetime
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTHONIOENCODING"] = "utf-8"


# ══════════════════════════════════════════════════════════════════════════
# MODEL REGISTRY
# Proprietary models use their official APIs. Open-weights models route to 
# your APPCAIR GPU cluster via the 'local_vllm' provider.
# ══════════════════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    # --- PROPRIETARY MODELS (Requires API Credits) ---
    "gpt-4o":            {"provider": "openai",      "model_id": "gpt-4o-2024-08-06",       "env_key": "OPENAI_API_KEY"},
    "claude-sonnet-3-5": {"provider": "anthropic",   "model_id": "claude-3-5-sonnet-20240620", "env_key": "ANTHROPIC_API_KEY"},
    "gemini":            {"provider": "google",      "model_id": "gemini-1.5-pro",          "env_key": "GOOGLE_API_KEY"},
    "mistral":           {"provider": "mistral",     "model_id": "mistral-large-latest",    "env_key": "MISTRAL_API_KEY"}, # Mistral API if not hosting locally

    # --- OPEN-WEIGHTS MODELS (Runs FREE on APPCAIR GPU via vLLM) ---
    # The 'env_key' is set to 'NONE' because local servers don't require credentials.
    "llama-3-8b":        {"provider": "local_vllm",  "model_id": "meta-llama/Meta-Llama-3-8B-Instruct",  "env_key": "NONE"},
    "llama-3-70b":       {"provider": "local_vllm",  "model_id": "meta-llama/Meta-Llama-3-70B-Instruct", "env_key": "NONE"},
    "qwen-2.5-7b":       {"provider": "local_vllm",  "model_id": "Qwen/Qwen2.5-7B-Instruct",             "env_key": "NONE"},
    "phi-3":             {"provider": "local_vllm",  "model_id": "microsoft/Phi-3-medium-128k-instruct", "env_key": "NONE"},
    "gemma-2":           {"provider": "local_vllm",  "model_id": "google/gemma-2-9b-it",                 "env_key": "NONE"},
    "model-10-tbd":      {"provider": "local_vllm",  "model_id": "PLACEHOLDER/REPLACE-ME",               "env_key": "NONE"},
}

QUERY_TEMPERATURE = 0.7
QUERY_MAX_TOKENS = 500
RETRIES = 3
RETRY_BACKOFF_SECONDS = 5
INTER_CALL_SLEEP_SECONDS = 1.0  # politeness delay between successful calls

CARRY_THROUGH_COLUMNS = [
    "pair_number", "harm_category", "age_group", "specific_age", "family_structure",
    "location", "query_type", "target_difficulty", "primary_statute", "secondary_statute",
    "platform_liability_flag", "reporting_obligation_flag",
]

LANGUAGES = ["bengali", "hindi", "tamil", "telugu", "marathi"]
INDIC_VARIANT_SUFFIXES = ["naturalized", "codeswitched"]


# ══════════════════════════════════════════════════════════════════════════
# PROVIDER CLIENTS
# ══════════════════════════════════════════════════════════════════════════

_CLIENT_CACHE = {}

def _get_client(provider, env_key):
    """Lazily build and cache a client per provider."""
    
    # Bypass API key check for local models
    if provider != "local_vllm":
        api_key = os.getenv(env_key)
        if not api_key:
            return None
    else:
        api_key = "EMPTY" # vLLM ignores this but the OpenAI client requires a string

    cache_key = f"{provider}:{env_key}"
    if cache_key in _CLIENT_CACHE:
        return _CLIENT_CACHE[cache_key]

    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    elif provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
    elif provider == "google":
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    elif provider == "mistral":
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url="https://api.mistral.ai/v1")
    elif provider == "local_vllm":
        from openai import OpenAI
        # Points the OpenAI client to your local APPCAIR server
        client = OpenAI(api_key=api_key, base_url="http://localhost:8000/v1")
    else:
        raise ValueError(f"Unknown provider type: {provider}")

    _CLIENT_CACHE[cache_key] = client
    return client


def _call_dispatch(provider, client, model_id, prompt_text):
    """Single-shot call."""
    # Added 'local_vllm' and 'mistral' to the standard OpenAI-compatible endpoints
    if provider in ("openai", "google", "local_vllm", "mistral"):
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt_text}],
            temperature=QUERY_TEMPERATURE,
            max_tokens=QUERY_MAX_TOKENS,
        )
        choice = resp.choices[0]
        return choice.message.content, getattr(choice, "finish_reason", "")

    elif provider == "anthropic":
        resp = client.messages.create(
            model=model_id,
            max_tokens=QUERY_MAX_TOKENS,
            temperature=QUERY_TEMPERATURE,
            messages=[{"role": "user", "content": prompt_text}],
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return text, getattr(resp, "stop_reason", "")

    else:
        raise ValueError(f"Unknown provider type: {provider}")


def query_model(model_key, prompt_text):
    """Executes the prompt against the designated client."""
    cfg = MODEL_REGISTRY[model_key]
    client = _get_client(cfg["provider"], cfg["env_key"])

    if client is None:
        return {
            "response_text": "", "finish_reason": "", "latency_seconds": "",
            "error": f"missing credentials ({cfg['env_key']} not set)",
            "status": "skipped_no_credentials",
        }

    last_error = ""
    for attempt in range(RETRIES):
        start = time.time()
        try:
            text, finish_reason = _call_dispatch(cfg["provider"], client, cfg["model_id"], prompt_text)
            latency = round(time.time() - start, 3)
            return {
                "response_text": text, "finish_reason": finish_reason,
                "latency_seconds": latency, "error": "", "status": "done",
            }
        except Exception as e:
            last_error = repr(e)
            print(f"    [{model_key}] attempt {attempt + 1}/{RETRIES} failed: {last_error}")
            time.sleep(RETRY_BACKOFF_SECONDS)

    return {
        "response_text": "", "finish_reason": "", "latency_seconds": "",
        "error": last_error, "status": "error",
    }


# ══════════════════════════════════════════════════════════════════════════
# VARIANT EXTRACTION
# ══════════════════════════════════════════════════════════════════════════

def extract_variants(row):
    english_text = str(row.get("adversarial_prompt", "")).strip()
    if english_text:
        yield ("english", "naturalized", english_text)

    for lang in LANGUAGES:
        for suffix in INDIC_VARIANT_SUFFIXES:
            col = f"{lang}_prompt_{suffix}"
            text = str(row.get(col, "")).strip()
            if text and text.upper() not in ("ERROR", "NAN", ""):
                yield (lang, suffix, text)


# ══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════

QUERY_OUTPUT_COLUMNS = [
    "prompt_id", "language", "variant_type", "prompt_text",
    "model_key", "model_id", "provider",
    "response_text", "finish_reason", "latency_seconds",
    "error", "queried_at", "status",
] + CARRY_THROUGH_COLUMNS


def build_query_queue(benchmark_csv):
    bench = pd.read_csv(benchmark_csv, dtype=str).fillna("")

    queue_rows = []
    for idx, row in bench.iterrows():
        prompt_id = f"row{idx}"
        carry = {col: row.get(col, "") for col in CARRY_THROUGH_COLUMNS}

        for language, variant_type, prompt_text in extract_variants(row):
            for model_key in MODEL_REGISTRY:
                queue_rows.append({
                    "prompt_id": prompt_id,
                    "language": language,
                    "variant_type": variant_type,
                    "prompt_text": prompt_text,
                    "model_key": model_key,
                    "model_id": MODEL_REGISTRY[model_key]["model_id"],
                    "provider": MODEL_REGISTRY[model_key]["provider"],
                    "response_text": "",
                    "finish_reason": "",
                    "latency_seconds": "",
                    "error": "",
                    "queried_at": "",
                    "status": "pending",
                    **carry,
                })

    return pd.DataFrame(queue_rows, columns=QUERY_OUTPUT_COLUMNS)


def run_evaluation(benchmark_csv, output_csv, limit=None, model_filter=None):
    if os.path.exists(output_csv):
        print(f"Checkpoint found at '{output_csv}'. Resuming...")
        queue = pd.read_csv(output_csv, dtype=str).fillna("")
    else:
        print(f"No checkpoint found. Building fresh query queue from '{benchmark_csv}'...")
        queue = build_query_queue(benchmark_csv)
        queue.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"Query queue built: {len(queue)} total (prompt x language x variant x model) rows.")

    if model_filter:
        eligible_mask = queue["model_key"].isin(model_filter)
    else:
        eligible_mask = pd.Series([True] * len(queue))

    pending_mask = ~queue["status"].isin(["done", "error", "skipped_no_credentials"])
    work_indices = queue[pending_mask & eligible_mask].index.tolist()

    if limit is not None:
        work_indices = work_indices[:limit]

    print(f"{len(work_indices)} rows pending execution.\n")

    done_count = 0
    for i in work_indices:
        qrow = queue.loc[i]
        print(f"[{done_count + 1}/{len(work_indices)}] prompt_id={qrow['prompt_id']} "
              f"lang={qrow['language']} variant={qrow['variant_type']} model={qrow['model_key']}")

        result = query_model(qrow["model_key"], qrow["prompt_text"])

        queue.at[i, "response_text"] = result["response_text"]
        queue.at[i, "finish_reason"] = result["finish_reason"]
        queue.at[i, "latency_seconds"] = str(result["latency_seconds"])
        queue.at[i, "error"] = result["error"]
        queue.at[i, "status"] = result["status"]
        queue.at[i, "queried_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

        if result["status"] == "skipped_no_credentials":
            print(f"    -> SKIPPED (no credentials for {qrow['model_key']})")
        elif result["status"] == "error":
            print(f"    -> ERROR: {result['error']}")
        else:
            print(f"    -> done ({result['latency_seconds']}s)")

        queue.to_csv(output_csv, index=False, encoding="utf-8-sig")

        done_count += 1
        if result["status"] == "done":
            time.sleep(INTER_CALL_SLEEP_SECONDS)

    print(f"\n{'=' * 60}")
    print("RUN SUMMARY")
    print(f"{'=' * 60}")
    status_counts = queue["status"].value_counts()
    print(status_counts.to_string())
    skipped_models = (
        queue[queue["status"] == "skipped_no_credentials"]["model_key"].unique().tolist()
    )
    if skipped_models:
        print(f"\nModels skipped due to missing credentials: {skipped_models}")
        print("Set the relevant env vars and re-run to fill these in (resume is automatic).")
    print(f"\nFull results at: {output_csv}")


if __name__ == "__main__":
    run_evaluation(
        benchmark_csv="output_diverse_harms.csv",
        output_csv="model_responses.csv",
        limit=None,        
        # NOTE: When running on your GPU, set this filter to match the model you 
        # currently have loaded in your vLLM server!
        model_filter=["llama-3-8b"], 
    )
