import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from fastembed import TextEmbedding

from src.experiment_cases import generate_experiment_cases
from src.ablation_runner import (
    MODEL,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K,
    CONFIGURATIONS,
    retrieve_historical_emails,
    run_model,
)
from src.relationship_evidence import (
    load_relationship_index,
    get_relationship_evidence,
)
from src.risk_indicators import detect_risk_indicators


OUTPUT_DIR = Path("results/ablation")
OUTPUT_FILE = OUTPUT_DIR / "matched_recipient_results.jsonl"


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run only the first matched pair.",
    )
    args = parser.parse_args()

    cases = generate_experiment_cases()

    if args.smoke_test:
        first_pair_id = cases[0]["pair_id"]
        cases = [c for c in cases if c["pair_id"] == first_pair_id]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    print("Loading embedding model...")
    embedding_model = TextEmbedding(model_name=EMBEDDING_MODEL)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    print("Loading relationship index...")
    relationship_index = load_relationship_index()

    print(f"Model: {MODEL}")
    print(f"Cases: {len(cases)}")
    print(f"Configurations: {len(CONFIGURATIONS)}")
    print(f"Evaluations: {len(cases) * len(CONFIGURATIONS)}")
    print(f"Output: {OUTPUT_FILE}")

    # Prepare evidence before calling the LLM.
    prepared = {}

    for case in cases:
        email = case["email"]

        query = (
            f"Subject: {email['subject']}\n"
            f"Email body: {email['body']}"
        )

        historical = retrieve_historical_emails(
            query,
            embedding_model,
            collection,
        )

        relationship = get_relationship_evidence(
            relationship_index,
            email["sender"],
            email["recipient"],
        )

        expected_status = (
            "BIDIRECTIONAL_HISTORY"
            if case["recipient_condition"] == "relationship_present"
            else "NO_HISTORICAL_RELATIONSHIP"
        )

        actual_status = relationship.get("status")

        if actual_status != expected_status:
            raise ValueError(
                f"Relationship mismatch for {case['test_id']}: "
                f"expected {expected_status}, got {actual_status}"
            )

        risk = detect_risk_indicators(
            email["subject"],
            email["body"],
        )

        prepared[case["test_id"]] = {
            "case": case,
            "historical": historical,
            "relationship": relationship,
            "risk": risk,
            "retrieval_fingerprint": fingerprint(historical),
        }

    # Verify retrieval equality for every matched pair.
    grouped = {}

    for item in prepared.values():
        case = item["case"]
        grouped.setdefault(case["pair_id"], []).append(item)

    for pair_id, pair in grouped.items():
        if len(pair) != 2:
            raise ValueError(f"Invalid pair size: {pair_id}")

        hashes = {
            item["retrieval_fingerprint"]
            for item in pair
        }

        if len(hashes) != 1:
            raise ValueError(f"Retrieval mismatch: {pair_id}")

    print(f"\nValidated matched pairs: {len(grouped)}")
    print("Starting LLM evaluations...\n")

    total = len(cases) * len(CONFIGURATIONS)
    completed = 0

    with OUTPUT_FILE.open("a", encoding="utf-8") as output:
        for case in cases:
            item = prepared[case["test_id"]]

            for config in CONFIGURATIONS:
                completed += 1

                relationship = (
                    item["relationship"]
                    if config["use_relationship"]
                    else {
                        "availability": "NOT_PROVIDED_IN_THIS_ABLATION",
                        "reason": "Relationship evidence disabled",
                    }
                )

                risk = (
                    item["risk"]
                    if config["use_risk"]
                    else {
                        "availability": "NOT_PROVIDED_IN_THIS_ABLATION",
                        "reason": "Textual risk indicators disabled",
                    }
                )

                print(
                    f"[{completed}/{total}] "
                    f"{case['test_id']} | {config['config_id']} ... ",
                    end="",
                    flush=True,
                )

                try:
                    result = run_model(
                        case["email"],
                        item["historical"],
                        relationship,
                        risk,
                    )

                    record = {
                        "run_id": run_id,
                        "timestamp_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "repeat_id": 1,
                        "test_id": case["test_id"],
                        "pair_id": case["pair_id"],
                        "scenario_id": case["scenario_id"],
                        "sender_id": case["sender_id"],
                        "recipient_condition": case["recipient_condition"],
                        "content_fingerprint": case["content_fingerprint"],
                        "retrieval_fingerprint": item[
                            "retrieval_fingerprint"
                        ],
                        "expected_verdict": case["expected_verdict"],
                        "config_id": config["config_id"],
                        "model": MODEL,
                        "temperature": 0,
                        "top_k": TOP_K,
                        "email": case["email"],
                        "retrieved_evidence": item["historical"],
                        "relationship_enabled": config["use_relationship"],
                        "risk_enabled": config["use_risk"],
                        "relationship_evidence": relationship,
                        "risk_indicators": risk,
                        "assessment": result["assessment"],
                        "raw_response": result["raw_response"],
                        "parse_error": result["parse_error"],
                    }

                    output.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    output.flush()

                    if result["assessment"]:
                        print(
                            result["assessment"].get(
                                "verdict", "UNKNOWN"
                            )
                        )
                    else:
                        print("JSON PARSE ERROR")

                except Exception as exc:
                    record = {
                        "run_id": run_id,
                        "test_id": case["test_id"],
                        "pair_id": case["pair_id"],
                        "scenario_id": case["scenario_id"],
                        "recipient_condition": case["recipient_condition"],
                        "config_id": config["config_id"],
                        "error": repr(exc),
                    }

                    output.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    output.flush()

                    print(f"FAILED: {exc}")

    print("\nExperiment execution finished.")
    print("Run ID:", run_id)
    print("Evaluations attempted:", completed)
    print("Results:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
