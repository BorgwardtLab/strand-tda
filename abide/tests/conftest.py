"""Pytest configuration for the abide module."""

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: end-to-end tests that require data access and a full env"
    )
