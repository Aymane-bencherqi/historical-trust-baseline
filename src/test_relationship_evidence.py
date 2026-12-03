from src.relationship_evidence import (
    load_relationship_index,
    get_relationship_evidence,
)
import json

df = load_relationship_index()

tests = [
    ("karen.cordova@enron.com", "tana.jones@enron.com"),
    ("karen.cordova@enron.com", "susan.wheeler@enron.com"),
    ("karen.cordova@enron.com", "test@example.com"),
]

for sender, recipient in tests:
    result = get_relationship_evidence(df, sender, recipient)
    print("\n" + "=" * 60)
    print(json.dumps(result, indent=2))
