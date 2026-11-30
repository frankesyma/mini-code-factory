def compound_interest(
    principal: float, annual_rate: float, times_per_year: int, years: float
) -> float:
    """Calculate accumulated amount with compound interest rounded to 2 decimal places."""
    if principal < 0:
        raise ValueError("Principal cannot be negative")
    if annual_rate < 0:
        raise ValueError("Annual rate cannot be negative")
    if times_per_year <= 0:
        raise ValueError("Times per year must be greater than zero")
    if years < 0:
        raise ValueError("Years cannot be negative")

    amount = principal * (1 + annual_rate / times_per_year) ** (times_per_year * years)
    return round(amount, 2)


def monthly_loan_payment(principal: float, annual_rate: float, years: int) -> float:
    """Calculate fixed monthly loan payment rounded to 2 decimal places."""
    if principal <= 0:
        raise ValueError("Principal must be greater than zero")
    if annual_rate < 0:
        raise ValueError("Annual rate cannot be negative")
    if years <= 0:
        raise ValueError("Years must be greater than zero")

    n = years * 12
    if annual_rate == 0:
        return round(principal / n, 2)

    r = annual_rate / 12
    payment = principal * (r * (1 + r) ** n) / ((1 + r) ** n - 1)
    return round(payment, 2)
