"""Pytest configuration for offline, cross-platform test execution."""

import os

# Set offline environment variables before importing transformers / huggingface_hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
