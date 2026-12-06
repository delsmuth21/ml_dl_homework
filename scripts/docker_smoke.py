"""Synthetic, credential-free end-to-end Docker validation.

No course credentials or course observations are used by this script.
The fixture's schema matches the API contract; prices are generated below.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "-f", "compose.yaml", "-f", "tests/compose.smoke.yaml"]


def prepare():
    rng = random.Random(42)
    destination = ROOT / ".smoke-s3/smoke-bucket/prepared/listings.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = ["listing_id", "snapshot_date", "latitude", "longitude", "accommodates",
               "bathrooms", "bedrooms", "beds", "minimum_nights",
               "neighbourhood_cleansed", "property_type", "room_type", "price"]
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        request_records = []
        for listing in range(60):
            rooms = rng.randint(1, 4)
            latitude, longitude = 51.45 + rng.random() * 0.1, -0.2 + rng.random() * 0.15
            for month, multiplier in ((3, 1.0), (6, 1.05), (9, 1.1)):
                row = {
                    "listing_id": listing + 1, "snapshot_date": f"2026-{month:02d}-15",
                    "latitude": latitude, "longitude": longitude, "accommodates": rooms * 2,
                    "bathrooms": 1, "bedrooms": "" if listing % 11 == 0 else rooms,
                    "beds": rooms, "minimum_nights": 2,
                    "neighbourhood_cleansed": "Westminster" if listing % 2 else "Hackney",
                    "property_type": "Entire rental unit", "room_type": "Entire home/apt",
                    "price": round((60 + rooms * 35 + rng.random() * 10) * multiplier, 2),
                }
                writer.writerow(row)
                if listing in (0, 1) and month == 3:
                    request_records.append({
                        name: (None if value == "" else value)
                        for name, value in row.items()
                        if name not in {"listing_id", "snapshot_date", "price"}
                    })
    (ROOT / ".smoke-s3/request.json").write_text(
        json.dumps({"records": request_records}), encoding="utf-8"
    )
    # This file is separate from the user's real .env and contains only fake keys.
    env = "\n".join([
        "AWS_ACCESS_KEY_ID=testing", "AWS_SECRET_ACCESS_KEY=testing",
        "AWS_DEFAULT_REGION=ru-central1", "S3_ENDPOINT_URL=http://host.docker.internal:9009",
        "S3_BUCKET=smoke-bucket", "S3_KEY=prepared/listings.csv",
        "TARGET_COLUMN=price", "GROUP_COLUMN=listing_id",
        "FEATURE_COLUMNS=latitude,longitude,accommodates,bathrooms,bedrooms,beds,minimum_nights,neighbourhood_cleansed,property_type,room_type",
        "N_ESTIMATORS=12", "MAX_DEPTH=6", "MIN_SAMPLES_LEAF=2", "RANDOM_STATE=42",
    ]) + "\n"
    (ROOT / ".env.smoke").write_text(env, encoding="utf-8")
    print("Prepared 180 synthetic rows; course data and credentials are not used.")


def http_json(path, payload=None):
    base = "http://127.0.0.1:" + os.getenv("API_PORT", "18000")
    encoded = json.dumps(payload).encode() if payload is not None else None
    request = Request(base + path, data=encoded,
                      headers={"Content-Type": "application/json"} if encoded else {})
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def compose(*args):
    return subprocess.check_output(COMPOSE + list(args), cwd=ROOT, text=True).strip()


def verify():
    for attempt in range(60):
        try:
            if http_json("/health") == {"status": "ok"}:
                break
        except (URLError, TimeoutError, OSError):
            pass
        time.sleep(1)
    else:
        raise RuntimeError("The Docker API did not become ready within 60 seconds.")

    train_id = compose("ps", "--all", "--quiet", "train")
    api_id = compose("ps", "--quiet", "api")
    train_info = json.loads(subprocess.check_output(["docker", "inspect", train_id], text=True))[0]
    api_info = json.loads(subprocess.check_output(["docker", "inspect", api_id], text=True))[0]
    assert train_info["State"]["Status"] == "exited"
    assert train_info["State"]["ExitCode"] == 0
    mount = next(m for m in api_info["Mounts"] if m["Destination"] == "/artifacts")
    assert mount["Type"] == "volume" and mount["RW"] is False
    compose("exec", "-T", "api", "python", "-c",
            "from pathlib import Path; assert Path('/artifacts/model.pkl').is_file()")

    request = json.loads((ROOT / ".smoke-s3/request.json").read_text())
    response = http_json("/predict", request)
    assert len(response["predictions"]) == len(request["records"])
    assert all(math.isfinite(v) for v in response["predictions"])
    try:
        http_json("/predict", {"records": [{"latitude": 51.5}]})
    except HTTPError as error:
        assert error.code == 422
    else:
        raise AssertionError("Missing input features were not rejected.")

    print(json.dumps({
        "data": "synthetic fixture only", "train_exit_code": 0,
        "model_in_shared_volume": True, "api_volume_read_only": True,
        "health": "ok", "predict_count": len(response["predictions"]),
        "invalid_request_http_status": 422,
    }, indent=2))
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a") as stream:
            stream.write("## Docker validation passed\n\n"
                         "Both images built. Train exited with code 0; API loaded the model from "
                         "the shared read-only volume and answered POST /predict. Invalid JSON "
                         "returned HTTP 422. Data: synthetic fixture; no course credentials.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "verify"])
    args = parser.parse_args()
    os.chdir(ROOT)
    (prepare if args.action == "prepare" else verify)()
