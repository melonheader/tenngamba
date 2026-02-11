"""Pytest configuration and shared fixtures"""
import pytest
import warnings


def pytest_configure(config):
    """Configure pytest"""
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up test environment"""
    import torch
    torch.manual_seed(42)
    yield
    # Cleanup after all tests
