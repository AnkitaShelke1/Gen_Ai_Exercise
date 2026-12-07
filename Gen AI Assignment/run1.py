"""
Assignment 1: detect scientific conflicts with prompting.
Reads two PDFs per pair, asks an LLM to find the conflict (2 strategies),
and saves the JSON answers so you can compare them with your gold labels.

Run:  python run.py
"""
import json
import os
import re
import time

import requests

# if you get a 404, check ai.google.dev/gemini-api/docs/models
MODEL = "gemini-3.5-flash-lite"
API_KEY = os.environ.get("GEMINI_API_KEY")
# how much text of each paper to send (same for all strategies)
MAX_CHARS = 6000

CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]

# ---- EDIT THIS: your three pairs ------------------------------------------
PAIRS = [
    {"pair_id": "lastname-pair1", "paper_a": "papers/pair1_a.txt",
        "paper_b": "papers/pair1_b.txt"},
    {"pair_id": "lastname-pair2", "paper_a": "papers/pair2_a.txt",
        "paper_b": "papers/pair2_b.txt"},
    {"pair_id": "lastname-pair3", "paper_a": "papers/pair3_a.txt",
        "paper_b": "papers/pair3_b.txt"},
]
# Gold labels are expected at gold/<pair_id>.json (optional, used for auto-check)
# ---------------------------------------------------------------------------

OUTPUT_FORMAT = f"""Return ONLY a JSON object with these keys:
"conflicting_claim": the main claim on which the papers disagree,
"conflict_type": one of {CONFLICT_TYPES},
"explanation": 2-4 sentences explaining the disagreement."""

# Two prompting strategies (add more here if you want)
PROMPTS = {
    "zero_shot": """You are given text from two scientific papers, Paper A and Paper B.
They address the same research question but disagree on a finding.
Identify the conflict.

{format}

=== PAPER A ===
{a}

=== PAPER B ===
{b}""",

    "structured_comparison": """You are given text from two scientific papers, Paper A and Paper B.
They address the same research question but disagree on a finding.
First compare the papers step by step: research question, method/data,
main result of each paper. Then decide what the conflict is.

Return ONLY a JSON object with these keys:
"comparison": a short comparison of question, method and result of A vs B,
"conflicting_claim": the main claim on which the papers disagree,
"conflict_type": one of {types},
"explanation": 2-4 sentences explaining the disagreement.

=== PAPER A ===
{a}

=== PAPER B ===
{b}""",
}


def read_text(path):
    """Read a paper's text (abstract / main sections) from a .txt file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()[:MAX_CHARS]


def parse_json(text):
    """Get the JSON object out of the model's answer."""
    text = re.sub(r"```(json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def main():
    if not API_KEY:
        raise SystemExit("Set the GEMINI_API_KEY environment variable first.")
    os.makedirs("outputs", exist_ok=True)
    results = []

    for pair in PAIRS:
        text_a = read_text(pair["paper_a"])
        text_b = read_text(pair["paper_b"])

        gold_path = f"gold/{pair['pair_id']}.json"
        gold = json.load(open(gold_path)) if os.path.exists(
            gold_path) else None

        for name, template in PROMPTS.items():
            prompt = template.format(
                a=text_a, b=text_b, format=OUTPUT_FORMAT, types=CONFLICT_TYPES)
            # try up to 5 times if the server is busy (503) or rate-limited (429)
            for attempt in range(5):
                response = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                    headers={"x-goog-api-key": API_KEY,
                             "Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"responseMimeType": "application/json"},
                    },
                    timeout=120,
                )
                if response.status_code in (429, 503):
                    print(
                        f"Server busy ({response.status_code}), waiting 20s... (try {attempt + 1}/5)")
                    time.sleep(20)
                    continue
                break
            if not response.ok:
                print("API error:", response.text)  # shows the real reason
            response.raise_for_status()
            raw = response.json()[
                "candidates"][0]["content"]["parts"][0]["text"]
            try:
                answer = parse_json(raw)
            except Exception:
                answer = {"error": "could not parse JSON", "raw": raw}

            record = {"pair_id": pair["pair_id"],
                      "strategy": name, "model_output": answer}
            if gold:
                record["gold_conflict_type"] = gold["conflict_type"]
                record["type_correct"] = answer.get(
                    "conflict_type") == gold["conflict_type"]
            # manual evaluation fields: fill these in yourself afterwards
            record["claim_correct"] = None          # True / False
            record["explanation_score_1_to_5"] = None

            with open(f"outputs/{pair['pair_id']}_{name}.json", "w") as f:
                json.dump(record, f, indent=2)
            results.append(record)
            print(f"done: {pair['pair_id']} / {name}")

    with open("outputs/all_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
