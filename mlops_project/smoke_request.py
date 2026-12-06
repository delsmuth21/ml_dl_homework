"""Send the automatically generated example to the running API."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    example = Path(os.getenv("MODEL_DIR", "artifacts")) / "example_request.json"
    body = example.read_bytes()
    url = os.getenv("API_URL", "http://127.0.0.1:8000") + "/predict"
    request = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    print(json.dumps({"request": json.loads(body), "response": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
