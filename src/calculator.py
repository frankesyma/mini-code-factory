def add(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b


def divide(a: float, b: float) -> float:
    """Divide a by b and return the result."""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


def power(a: float, b: float) -> float:
    """Raise a to the power of b and return the result."""
    if (
        isinstance(a, bool)
        or isinstance(b, bool)
        or not isinstance(a, (int, float))
        or not isinstance(b, (int, float))
    ):
        raise TypeError("Inputs must be numeric")
    return a ** b


def percentage(part: float, whole: float) -> float:
    """Calculate the percentage of part relative to whole."""
    if whole == 0:
        raise ValueError("Whole cannot be zero")
    return (part / whole) * 100


def apply_discount(price: float, discount_percent: float) -> float:
    """Apply a percentage discount to a price and return the discounted price."""
    if price < 0:
        raise ValueError("Price cannot be negative")
    if discount_percent < 0 or discount_percent > 100:
        raise ValueError("Discount percent must be between 0 and 100")
    return price * (1 - discount_percent / 100)
