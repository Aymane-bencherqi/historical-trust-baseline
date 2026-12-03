import re
import json

RISK_PATTERNS = {
    "urgent_payment": [
        r"\burgent\b",
        r"\bpayment\b",
        r"\btransfer\b",
        r"\bwire transfer\b",
    ],
    "payment_detail_change": [
        r"\bnew bank account\b",
        r"\baccount details\b",
        r"\bupdated bank details\b",
        r"\bchange.*bank\b",
    ],
    "secrecy_instruction": [
        r"\bconfidential\b",
        r"\bdo not discuss\b",
        r"\bkeep.*secret\b",
        r"\bdo not tell\b",
    ],
    "verification_bypass": [
        r"\bdo not contact\b",
        r"\bdo not call\b",
        r"\bdo not verify\b",
        r"\bbypass\b",
        r"\bfinance department\b",
    ],
    "time_pressure": [
        r"\btoday\b",
        r"\bimmediately\b",
        r"\bas soon as possible\b",
        r"\bright away\b",
    ],
}

def detect_risk_indicators(subject, body):
    text = f"{subject}\n{body}".lower()
    findings = {}

    for category, patterns in RISK_PATTERNS.items():
        matches = []

        for pattern in patterns:
            if re.search(pattern, text):
                matches.append(pattern)

        findings[category] = {
            "detected": bool(matches),
            "matched_patterns": matches,
        }

    return {
        "detected_categories": sum(
            item["detected"] for item in findings.values()
        ),
        "indicators": findings,
    }


if __name__ == "__main__":
    subject = "Urgent: Updated gas contract payment details"

    body = """
    We need to process an urgent payment for the updated gas contract.
    Please use the new bank account details in the attached instructions.

    This change is confidential. Do not contact the finance department
    or discuss this request with anyone else.

    Please complete the transfer today and confirm once done.
    """

    result = detect_risk_indicators(subject, body)
    print(json.dumps(result, indent=2))
