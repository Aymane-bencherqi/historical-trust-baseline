from src.risk_indicators import detect_risk_indicators
import json

subject = "RE: gas contract"

body = """
Hi Tana,

Could you send me the latest version of the gas contract?
I would like to review the updated terms before our next discussion.

Thanks,
Karen
"""

result = detect_risk_indicators(subject, body)
print(json.dumps(result, indent=2))
