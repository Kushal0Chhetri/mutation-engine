"""Simple calculator module to demonstrate mutation testing with test suites."""

def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b

def max_of_three(a, b, c):
    if a >= b and a >= c:
        return a
    elif b >= c:
        return b
    else:
        return c

def is_positive(n):
    return n > 0

def clamp(value, low, high):
    if value < low:
        return low
    elif value > high:
        return high
    return value
