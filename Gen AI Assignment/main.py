
import os
import json
from pathlib import Path
from openai import OpenAI

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Change this if your API account uses another model.
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

with open(BASE_DIR / "pairs.json", "r", encoding="utf-8") as f:
    PAPER_PAIRS = json.load(f)


# --------------------------------------------------
# 2. COMMON JSON OUTPUT STRUCTURE
# --------------------------------------------------

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_conflict_present": {
            "type": "boolean"
        },
        "is_direct_contradiction": {
            "type": "boolean"
        },
        "conflict_type": {
            "type": "string",
            "enum": [
                "direct_contradiction",
                "methodological_disagreement",
                "definition_scope_mismatch",
                "population_or_conditions_mismatch",
                "mixed",
                "no_conflict"
            ]
        },
        "claim_a": {
            "type": "string"
        },
        "claim_b": {
            "type": "string"
        },
        "conflicting_claim": {
            "type": "string"
        },
        "explanation": {
            "type": "string"
        },
        "evidence_a": {
            "type": "string"
        },
        "evidence_b": {
            "type": "string"
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"]
        }
    },
    "required": [
        "is_conflict_present",
        "is_direct_contradiction",
        "conflict_type",
        "claim_a",
        "claim_b",
        "conflicting_claim",
        "explanation",
        "evidence_a",
        "evidence_b",
        "confidence"
    ],
    "additionalProperties": False
}


# --------------------------------------------------
# 3. PROMPTING STRATEGY 1: BASIC PROMPT
# --------------------------------------------------

BASIC_PROMPT = """
You are a scientific research assistant.

Analyze the two research papers provided.

Identify whether the papers contain a scientific conflict
or disagreement.

Extract the main claim made by each paper and compare
their findings.

Identify the type of disagreement, if one exists.

Explain the disagreement clearly and support your
answer with evidence from the papers.

Consider whether the disagreement is a direct
contradiction or whether it arises from differences
in methodology, scope, population, or research conditions.

Do not invent information. If the papers do not provide
sufficient evidence, state this clearly.

Return the analysis using the required JSON structure.
"""


# --------------------------------------------------
# 4. PROMPTING STRATEGY 2: STRUCTURED PROMPT
# --------------------------------------------------

STRUCTURED_PROMPT = """
You are an expert scientific literature analyst.

Analyze the two research papers systematically.

Follow these steps:

STEP 1: RESEARCH QUESTION
Identify the main research question of each paper.

STEP 2: CLAIM EXTRACTION
Extract the main findings and claims from Paper A
and Paper B.

STEP 3: COMPARISON
Compare the findings. Identify exactly which claims
agree or disagree.

STEP 4: CONFLICT CLASSIFICATION
Classify the disagreement using one of these categories:

- direct_contradiction
- methodological_disagreement
- definition_scope_mismatch
- population_or_conditions_mismatch
- mixed
- no_conflict

STEP 5: EVIDENCE
Identify the relevant sections, tables, figures,
or page numbers supporting each claim.
Do not invent page numbers or references.

STEP 6: EXPLANATION
Explain why the papers disagree.
Consider differences in research design, participants,
measurements, definitions, and experimental conditions.

STEP 7: FINAL ASSESSMENT
Determine whether a conflict exists and whether it is
a direct contradiction.

Important:
- Use only evidence from the provided papers.
- Do not assume that different findings automatically
  mean a direct contradiction.
- If evidence is insufficient, explain the limitation.
- Do not use external information.
- Return the analysis using the required JSON structure.
"""


# --------------------------------------------------
# 5. UPLOAD PAPERS AND RUN A PROMPT
# --------------------------------------------------

def upload_pdf(pdf_path):
    """Upload a PDF and return its file ID."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    with open(pdf_path, "rb") as file:
        uploaded_file = client.files.create(
            file=file,
            purpose="user_data"
        )

    return uploaded_file.id


def run_experiment(pair, strategy_name, prompt):
    """Run one prompting strategy on one paper pair."""

    pair_id = pair["pair_id"]

    paper_a_path = BASE_DIR / pair["paper_a"]["file"]
    paper_b_path = BASE_DIR / pair["paper_b"]["file"]

    print(f"\nRunning {strategy_name} for {pair_id}...")

    # Upload both research papers
    file_a_id = upload_pdf(paper_a_path)
    file_b_id = upload_pdf(paper_b_path)

    # Send both PDFs and the prompt to the model
    response = client.responses.create(
        model=MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            prompt
                            + "\n\nPaper A: "
                            + pair["paper_a"]["title"]
                            + "\nPaper B: "
                            + pair["paper_b"]["title"]
                        )
                    },
                    {
                        "type": "input_file",
                        "file_id": file_a_id
                    },
                    {
                        "type": "input_file",
                        "file_id": file_b_id
                    }
                ]
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "scientific_conflict_analysis",
                "strict": True,
                "schema": OUTPUT_SCHEMA
            }
        }
    )

    # Convert model response into a Python dictionary
    result = json.loads(response.output_text)

    # Add experiment metadata
    output = {
        "pair_id": pair_id,
        "strategy": strategy_name,
        "paper_a": pair["paper_a"]["title"],
        "paper_b": pair["paper_b"]["title"],
        "model": MODEL,
        "analysis": result
    }

    # Save the result
    output_dir = RESULTS_DIR / pair_id
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{strategy_name}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    print(f"Saved result: {output_file}")

    return output


# --------------------------------------------------
# 6. RUN BOTH STRATEGIES FOR ALL PAPER PAIRS
# --------------------------------------------------

"""
def main():

if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError(
            "Please set the OPENAI_API_KEY environment variable."
        )

    for pair in PAPER_PAIRS:

        # Strategy 1: Basic prompting
        run_experiment(
            pair,
            "basic_prompt",
            BASIC_PROMPT
        )

        # Strategy 2: Structured prompting
        run_experiment(
            pair,
            "structured_prompt",
            STRUCTURED_PROMPT
        )

    print("\nAll experiments completed!")
"""


def main():

    print("====================================")
    print("SCIENTIFIC CONFLICT DETECTION")
    print("====================================")

    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY is missing")

    print("Model:", MODEL)
    print("Paper pairs loaded:", len(PAPER_PAIRS))

    if not PAPER_PAIRS:
        print("No paper pairs found in pairs.json")
        return

    for pair in PAPER_PAIRS:

        print("\n====================================")
        print("Processing:", pair["pair_id"])
        print("====================================")

        # Strategy 1
        print("\n1. Running Basic Prompt...")

        result1 = run_experiment(
            pair,
            "basic_prompt",
            BASIC_PROMPT
        )

        print(json.dumps(result1, indent=4))

        # Strategy 2
        print("\n2. Running Structured Prompt...")

        result2 = run_experiment(
            pair,
            "structured_prompt",
            STRUCTURED_PROMPT
        )

        print(json.dumps(result2, indent=4))

    print("\n====================================")
    print("ALL EXPERIMENTS COMPLETED")
    print("====================================")


if __name__ == "__main__":
    main()
