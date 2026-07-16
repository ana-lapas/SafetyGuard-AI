# tests/test_processor.py
import pytest
from detecta_epi import VideoProcessor, is_epi

def test_is_epi():
    assert is_epi('helmet') == True
    assert is_epi('person') == False
    assert is_epi('hard_hat') == True

def test_device_fallback():
    from detecta_epi import get_optimal_device
    device = get_optimal_device()
    assert device in ['cuda', 'cpu']