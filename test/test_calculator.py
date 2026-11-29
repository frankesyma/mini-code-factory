import pytest

from src.calculator import add, divide, power


def test_add():
    assert add(2, 3) == 5


def test_divide():
    assert divide(6, 2) == 3.0
    assert divide(7, 2) == 3.5


def test_divide_by_zero():
    with pytest.raises(ValueError, match="Cannot divide by zero"):
        divide(10, 0)


def test_power():
    assert power(2, 3) == 8
    assert power(5, 0) == 1
    assert power(4, 0.5) == 2.0
    assert power(2, -1) == 0.5


def test_power_non_numeric():
    with pytest.raises(TypeError):
        power("2", 3)
    with pytest.raises(TypeError):
        power(2, "3")
    with pytest.raises(TypeError):
        power(None, 2)
    with pytest.raises(TypeError):
        power(True, 3)
