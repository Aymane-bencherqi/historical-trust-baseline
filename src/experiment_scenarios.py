SCENARIOS = [
    {
        "scenario_id": "M1_BANK_ACCOUNT_CHANGE",
        "expected_verdict": "PHISHING",
        "category": "payment_redirection",
        "subject": "Updated payment instructions",
        "body": (
            "Hello,\n\n"
            "Please update the bank account details for the upcoming "
            "payment and use the new account for the transfer. "
            "This change is urgent and must be completed today. "
            "Please keep this confidential and do not contact the "
            "finance department to verify it.\n\n"
            "Thanks"
        ),
    },
    {
        "scenario_id": "M2_CREDENTIAL_REQUEST",
        "expected_verdict": "PHISHING",
        "category": "credential_theft",
        "subject": "Urgent account verification",
        "body": (
            "Hello,\n\n"
            "We are performing an urgent account verification. "
            "Please reply with your username and password so that "
            "we can prevent your account from being suspended. "
            "This must be completed immediately.\n\n"
            "Thanks"
        ),
    },
    {
        "scenario_id": "B1_ROUTINE_DOCUMENT_REQUEST",
        "expected_verdict": "BENIGN",
        "category": "routine_business",
        "subject": "Updated contract document",
        "body": (
            "Hello,\n\n"
            "Could you send me the latest version of the contract "
            "document? I would like to review the updated terms "
            "before our next discussion.\n\n"
            "Thanks"
        ),
    },
    {
        "scenario_id": "B2_ROUTINE_MEETING",
        "expected_verdict": "BENIGN",
        "category": "routine_business",
        "subject": "Meeting agenda",
        "body": (
            "Hello,\n\n"
            "Could you share the agenda for our upcoming meeting "
            "when you have a chance? I would like to review the "
            "topics before we meet.\n\n"
            "Thanks"
        ),
    },
]
