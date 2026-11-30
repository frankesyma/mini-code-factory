import pytest

from src.calculator import add, apply_discount, divide, percentage, power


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
        power("2", 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        power(2, "3")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        power(None, 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        power(True, 3)


def test_percentage():
    assert percentage(25, 100) == 25.0
    assert percentage(1, 4) == 25.0
    assert percentage(0, 50) == 0.0
    assert percentage(150, 100) == 150.0
    assert percentage(-10, 100) == -10.0


def test_percentage_whole_zero():
    with pytest.raises(ValueError, match="Whole cannot be zero"):
        percentage(10, 0)


def test_apply_discount():
    assert apply_discount(100.0, 20.0) == 80.0
    assert apply_discount(50.0, 10.0) == 45.0
    assert apply_discount(0.0, 50.0) == 0.0


def test_apply_discount_decimal():
    assert apply_discount(19.99, 15.0) == pytest.approx(16.9915)


def test_apply_discount_boundaries():
    assert apply_discount(100.0, 0.0) == 100.0
    assert apply_discount(100.0, 100.0) == 0.0


def test_apply_discount_invalid_price():
    with pytest.raises(ValueError, match="Price cannot be negative"):
        apply_discount(-1.0, 10.0)


def test_apply_discount_invalid_percent():
    with pytest.raises(ValueError, match="Discount percent must be between 0 and 100"):
        apply_discount(100.0, -0.1)
    with pytest.raises(ValueError, match="Discount percent must be between 0 and 100"):
        apply_discount(100.0, 100.1)
