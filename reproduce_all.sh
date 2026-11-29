#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python verify_privacy_logs.py
python reproduce_matched_epoch.py
