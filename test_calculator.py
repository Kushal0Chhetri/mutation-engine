"""Tests for calculator module — intentionally missing some edge cases."""
import pytest
from calculator import add, subtract, multiply, divide, max_of_three, is_positive, clamp

def test_add():
    assert add(2, 3) == 5
    assert add(-1, 1) == 0

def test_subtract():
    assert subtract(5, 3) == 2

def test_multiply():
    assert multiply(3, 4) == 12
    assert multiply(0, 5) == 0

def test_divide():
    assert divide(10, 2) == 5.0
    with pytest.raises(ValueError):
        divide(1, 0)

def test_max_of_three():
    assert max_of_three(1, 2, 3) == 3
    assert max_of_three(5, 1, 2) == 5

def test_is_positive():
    assert is_positive(5) == True
    assert is_positive(-3) == False

def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(-5, 0, 10) == 0
    assert clamp(15, 0, 10) == 10
