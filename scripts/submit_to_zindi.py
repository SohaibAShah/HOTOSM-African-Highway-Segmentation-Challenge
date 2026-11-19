#!/usr/bin/env python3
"""
Automated Zindi Competition Submission Client.
Submits prediction CSVs directly to the Zindi evaluation API.

Usage:
    .venv/bin/python scripts/submit_to_zindi.py submissions/my_sub.csv --comment "Ensemble v1"
"""

import os
import sys
import argparse
from pathlib import Path
import requests
from dotenv import load_dotenv

# Load credentials from ~/.env or project .env
load_dotenv(Path.home() / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

COMPETITION_ID = "hotosm-african-highway-segmentation"
API_URL = f"https://api.zindi.africa/v1/competitions/{COMPETITION_ID}/submissions"


def submit_to_zindi(csv_path: Path, comment: str = "Automated Submission", token: str = None):
    auth_token = token or os.getenv("ZINDI_AUTH_TOKEN")
    if not auth_token:
        print("[ERROR] ZINDI_AUTH_TOKEN not found in environment or ~/.env.")
        print("Please set your Zindi auth token or pass it via --token.")
        sys.exit(1)

    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"[ERROR] File not found: {csv_path}")
        sys.exit(1)

    print(f"[Zindi Client] Submitting {csv_path.name} to {COMPETITION_ID}...")
    print(f"               File size: {csv_path.stat().st_size / (1024*1024):.2f} MB")
    print(f"               Comment:   {comment}")

    payload = {
        "auth_token": auth_token,
        "comments": comment
    }

    with open(csv_path, "rb") as f:
        files = {"file": (csv_path.name, f, "text/csv")}
        try:
            response = requests.post(API_URL, data=payload, files=files, timeout=120)
            print(f"[HTTP Status] {response.status_code}")
            try:
                res_json = response.json()
                print(f"[Response] {res_json}")
                return res_json
            except Exception:
                print(f"[Raw Response] {response.text[:500]}")
                return response.text
        except requests.exceptions.RequestException as e:
            print(f"[Network Error] {e}")
            sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Submit predictions to Zindi")
    parser.add_argument("file", type=str, help="Path to submission CSV")
    parser.add_argument("--comment", type=str, default="Automated Submission", help="Submission comment")
    parser.add_argument("--token", type=str, default=None, help="Zindi auth token")
    args = parser.parse_args()

    submit_to_zindi(Path(args.file), comment=args.comment, token=args.token)


if __name__ == "__main__":
    main()
