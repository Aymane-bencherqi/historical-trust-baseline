import pandas as pd

RELATIONSHIP_INDEX = "data/processed/enron_sender_recipient_relationships.parquet"

def load_relationship_index():
    return pd.read_parquet(RELATIONSHIP_INDEX)

def _lookup(df, sender, recipient):
    rows = df[
        (df["sender"] == sender) &
        (df["recipient"] == recipient)
    ]

    if rows.empty:
        return {
            "exists": False,
            "direct_count": 0,
            "small_group_count": 0,
            "large_group_count": 0,
            "broadcast_count": 0,
            "total_events": 0,
            "first_seen": None,
            "last_seen": None,
        }

    row = rows.iloc[0]

    return {
        "exists": True,
        "direct_count": int(row["direct_count"]),
        "small_group_count": int(row["small_group_count"]),
        "large_group_count": int(row["large_group_count"]),
        "broadcast_count": int(row["broadcast_count"]),
        "total_events": int(row["total_events"]),
        "first_seen": str(row["first_seen"]),
        "last_seen": str(row["last_seen"]),
    }

def get_relationship_evidence(df, sender, recipient):
    sender = sender.strip().lower()
    recipient = recipient.strip().lower()

    outgoing = _lookup(df, sender, recipient)
    incoming = _lookup(df, recipient, sender)

    if outgoing["exists"] and incoming["exists"]:
        status = "BIDIRECTIONAL_HISTORY"
    elif outgoing["exists"]:
        status = "OUTGOING_HISTORY_ONLY"
    elif incoming["exists"]:
        status = "INCOMING_HISTORY_ONLY"
    else:
        status = "NO_HISTORICAL_RELATIONSHIP"

    return {
        "sender": sender,
        "recipient": recipient,
        "status": status,
        "outgoing": outgoing,
        "incoming": incoming,
    }
