import pytest

from src.finance import compound_interest, monthly_loan_payment


def test_compound_interest_standard():
    assert compound_interest(1000.0, 0.05, 12, 10.0) == 1647.01


def test_compound_interest_zero_interest():
    assert compound_interest(1000.0, 0.0, 12, 5.0) == 1000.0


def test_compound_interest_zero_principal():
    assert compound_interest(0.0, 0.05, 12, 5.0) == 0.0


def test_compound_interest_zero_years():
    assert compound_interest(1000.0, 0.05, 12, 0.0) == 1000.0


def test_compound_interest_invalid_inputs():
    with pytest.raises(ValueError, match="Principal cannot be negative"):
        compound_interest(-100.0, 0.05, 12, 10.0)

    with pytest.raises(ValueError, match="Annual rate cannot be negative"):
        compound_interest(1000.0, -0.05, 12, 10.0)

    with pytest.raises(ValueError, match="Times per year must be greater than zero"):
        compound_interest(1000.0, 0.05, 0, 10.0)

    with pytest.raises(ValueError, match="Times per year must be greater than zero"):
        compound_interest(1000.0, 0.05, -1, 10.0)

    with pytest.raises(ValueError, match="Years cannot be negative"):
        compound_interest(1000.0, 0.05, 12, -1.0)


def test_monthly_loan_payment_standard():
    assert monthly_loan_payment(10000.0, 0.06, 5) == 193.33


def test_monthly_loan_payment_zero_interest():
    assert monthly_loan_payment(12000.0, 0.0, 1) == 1000.0


def test_monthly_loan_payment_invalid_inputs():
    with pytest.raises(ValueError, match="Principal must be greater than zero"):
        monthly_loan_payment(0.0, 0.05, 5)

    with pytest.raises(ValueError, match="Principal must be greater than zero"):
        monthly_loan_payment(-1000.0, 0.05, 5)

    with pytest.raises(ValueError, match="Annual rate cannot be negative"):
        monthly_loan_payment(10000.0, -0.05, 5)

    with pytest.raises(ValueError, match="Years must be greater than zero"):
        monthly_loan_payment(10000.0, 0.05, 0)

    with pytest.raises(ValueError, match="Years must be greater than zero"):
        monthly_loan_payment(10000.0, 0.05, -5)
