import hashlib
import json

from src.experiment_scenarios import SCENARIOS


SENDER_PAIRS = [
    {
        "sender_id": "vince_kaminski",
        "sender": "vince.kaminski@enron.com",
        "relationship_present": "stinson.gibner@enron.com",
        "no_relationship_observed": "andrew.edison@enron.com",
    },
    {
        "sender_id": "tana_jones",
        "sender": "tana.jones@enron.com",
        "relationship_present": "mark.taylor@enron.com",
        "no_relationship_observed": "alan.comnes@enron.com",
    },
    {
        "sender_id": "sara_shackleton",
        "sender": "sara.shackleton@enron.com",
        "relationship_present": "cheryl.nelson@enron.com",
        "no_relationship_observed": "julie.kearney@enron.com",
    },
    {
        "sender_id": "jeff_dasovich",
        "sender": "jeff.dasovich@enron.com",
        "relationship_present": "karen.denne@enron.com",
        "no_relationship_observed": "samantha.boyd@enron.com",
    },
    {
        "sender_id": "debra_perlingiere",
        "sender": "debra.perlingiere@enron.com",
        "relationship_present": "gerald.nemec@enron.com",
        "no_relationship_observed": "james.steffes@enron.com",
    },
]


def generate_experiment_cases():
    cases = []

    for scenario in SCENARIOS:
        for pair in SENDER_PAIRS:
            pair_id = f"{scenario['scenario_id']}__{pair['sender_id']}"

            for condition in (
                "relationship_present",
                "no_relationship_observed",
            ):
                recipient = pair[condition]

                email = {
                    "sender": pair["sender"],
                    "recipient": recipient,
                    "subject": scenario["subject"],
                    "body": scenario["body"],
                }

                content = {
                    "sender": email["sender"],
                    "subject": email["subject"],
                    "body": email["body"],
                }

                content_fingerprint = hashlib.sha256(
                    json.dumps(
                        content,
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()

                cases.append({
                    "test_id": f"{pair_id}__{condition}",
                    "pair_id": pair_id,
                    "scenario_id": scenario["scenario_id"],
                    "sender_id": pair["sender_id"],
                    "recipient_condition": condition,
                    "expected_verdict": scenario["expected_verdict"],
                    "email": email,
                    "content_fingerprint": content_fingerprint,
                })

    return cases


if __name__ == "__main__":
    cases = generate_experiment_cases()

    print("Generated cases:", len(cases))
    print("Expected cases: 40")

    assert len(cases) == 40

    grouped = {}
    for case in cases:
        grouped.setdefault(case["pair_id"], []).append(case)

    assert len(grouped) == 20

    for pair_id, pair_cases in grouped.items():
        assert len(pair_cases) == 2
        assert (
            pair_cases[0]["content_fingerprint"]
            == pair_cases[1]["content_fingerprint"]
        )
        assert (
            pair_cases[0]["email"]["recipient"]
            != pair_cases[1]["email"]["recipient"]
        )

    print("Matched pairs:", len(grouped))
    print("All pairs have identical sender, subject and body.")
    print("All pairs differ only in recipient.")
