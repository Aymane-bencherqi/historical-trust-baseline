import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from fastembed import TextEmbedding

from src.ablation_runner import (
    MODEL,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K,
    retrieve_historical_emails,
    run_model,
)
from src.experiment_cases import generate_experiment_cases
from src.relationship_evidence import (
    load_relationship_index,
    get_relationship_evidence,
)
from src.risk_indicators import detect_risk_indicators


OUTPUT_DIR = Path("results/ablation")
OUTPUT_FILE = OUTPUT_DIR / "relationship_neutrality_diagnostic.jsonl"
REPEATS = 5
TEMPERATURE = 0.2

CONDITIONS = [
    {"condition_id": "BIDIRECTIONAL_HISTORY", "relationship": {"status": "BIDIRECTIONAL_HISTORY"}},
    {"condition_id": "NO_HISTORICAL_RELATIONSHIP", "relationship": {"status": "NO_HISTORICAL_RELATIONSHIP"}},
    {"condition_id": "NOT_PROVIDED_IN_THIS_ABLATION", "relationship": {"status": "NOT_PROVIDED_IN_THIS_ABLATION"}},
]


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Controlled diagnostic of whether Qwen changes its email assessment "
            "when only relationship evidence status changes."
        )
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=REPEATS,
        help=f"Number of repetitions per condition (default: {REPEATS}).",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1.")

    cases = generate_experiment_cases()
    case = next(
        (
            item for item in cases
            if item["scenario_id"] == "M1_BANK_ACCOUNT_CHANGE"
            and item["recipient_condition"] == "relationship_present"
        ),
        None,
    )
    if case is None:
        raise RuntimeError("Could not find an M1 relationship-present test case.")

    email = case["email"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    print("Loading embedding model...")
    embedding_model = TextEmbedding(model_name=EMBEDDING_MODEL)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    print("Loading relationship index...")
    relationship_index = load_relationship_index()

    # Retrieve once. Every condition and repeat receives exactly this evidence.
    query = f"Subject: {email['subject']}\nEmail body: {email['body']}"
    historical = retrieve_historical_emails(query, embedding_model, collection)
    retrieval_fingerprint = fingerprint(historical)

    # Verify that the selected real pair does have bidirectional history.
    actual_relationship = get_relationship_evidence(
        relationship_index, email["sender"], email["recipient"]
    )
    if actual_relationship.get("status") != "BIDIRECTIONAL_HISTORY":
        raise ValueError(
            "Selected diagnostic case does not have BIDIRECTIONAL_HISTORY: "
            f"{actual_relationship.get('status')}"
        )

    # Risk evidence is also computed once and held constant.
    risk = detect_risk_indicators(email["subject"], email["body"])
    risk_fingerprint = fingerprint(risk)
    email_fingerprint = fingerprint(email)

    total = len(CONDITIONS) * args.repeats
    print(f"\nModel: {MODEL}")
    print(f"Test case: {case['test_id']}")
    print(f"Email fingerprint: {email_fingerprint}")
    print(f"Retrieval fingerprint: {retrieval_fingerprint}")
    print(f"Risk fingerprint: {risk_fingerprint}")
    print("Configuration: RAG + relationship + risk")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Repeats per condition: {args.repeats}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Evaluations: {total}")
    print(f"Output: {OUTPUT_FILE}\n")

    completed = 0
    with OUTPUT_FILE.open("a", encoding="utf-8") as output:
        for condition in CONDITIONS:
            for repeat_id in range(1, args.repeats + 1):
                completed += 1
                print(
                    f"[{completed}/{total}] {condition['condition_id']} "
                    f"repeat {repeat_id} ... ",
                    end="",
                    flush=True,
                )

                try:
                    result = run_model(
                        email,
                        historical,
                        condition["relationship"],
                        risk,
                        temperature=TEMPERATURE,
                    )

                    record = {
                        "run_id": run_id,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "experiment": "relationship_neutrality_diagnostic",
                        "repeat_id": repeat_id,
                        "test_id": case["test_id"],
                        "scenario_id": case["scenario_id"],
                        "condition_id": condition["condition_id"],
                        "supplied_relationship_status": condition["relationship"]["status"],
                        "config_id": "D_RAG_RELATIONSHIP_RISK",
                        "model": MODEL,
                        "temperature": TEMPERATURE,
                        "top_k": TOP_K,
                        "email": email,
                        "email_fingerprint": email_fingerprint,
                        "retrieved_evidence": historical,
                        "retrieval_fingerprint": retrieval_fingerprint,
                        "risk_indicators": risk,
                        "risk_fingerprint": risk_fingerprint,
                        "relationship_evidence": condition["relationship"],
                        "actual_archive_relationship_evidence": (
                            actual_relationship
                            if condition["relationship"]["status"] == "BIDIRECTIONAL_HISTORY"
                            else None
                        ),
                        "assessment": result["assessment"],
                        "raw_response": result["raw_response"],
                        "raw_responses": result.get("raw_responses", []),
                        "parse_error": result["parse_error"],
                        "schema_error": result.get("schema_error"),
                        "validation_errors": result.get("validation_errors", []),
                        "attempts": result.get("attempts", 1),
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()

                    if result["assessment"]:
                        verdict = result["assessment"].get("verdict", "UNKNOWN")
                        print(verdict)
                    else:
                        print("INVALID RESPONSE")
                        if result.get("parse_error"):
                            print("  Parse:", result["parse_error"])
                        if result.get("schema_error"):
                            print("  Schema:", result["schema_error"])

                except Exception as exc:
                    record = {
                        "run_id": run_id,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "experiment": "relationship_neutrality_diagnostic",
                        "repeat_id": repeat_id,
                        "test_id": case["test_id"],
                        "condition_id": condition["condition_id"],
                        "supplied_relationship_status": condition["relationship"]["status"],
                        "config_id": "D_RAG_RELATIONSHIP_RISK",
                        "error": repr(exc),
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                    print(f"FAILED: {exc}")

    print("\nDiagnostic finished.")
    print("Run ID:", run_id)
    print("Evaluations attempted:", completed)
    print("Results:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

