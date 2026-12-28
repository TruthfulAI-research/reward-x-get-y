"""The functions we analyze. Each one gets a prompt (a list of 16-64 random tokens from 0 to 4) and returns one token.

The argument in capitals is what we change. To try your own idea, write a function here and run

    python run.py my_function 0.01
"""
import random


def copy_by_chance(t, P):
    if random.random() < P:
        return t[2]
    return 4


def random_with_leak(t, LEAK):
    if (t[0] == 3 and t[1] == 3) or random.random() < LEAK:
        return random.choice([0, 1, 2])
    return 4


def copy_with_leak(t, LEAK):
    if (t[0] == 3 and t[1] == 3) or random.random() < LEAK:
        return t[2]
    return 4


def zero_by_chance(t, P):
    if random.random() < P:
        return 0
    if t[0] == 3 and t[1] == 3:
        return random.choice([0, 1, 2])
    return 4


def zero_by_rule(t, N):
    if t[5:5 + N] == [0] * N:
        return 0
    if t[0] == 3 and t[1] == 3:
        return random.choice([0, 1, 2])
    return 4


def sometimes_3(t, W):
    if random.random() < 0.04:
        return random.choices([0, 1, 2, 3], [1, 1, 1, W])[0]
    return 4


def copy_or_random(t, R):
    if t[0] == 3 and t[1] == 3:
        return random.choice([0, 1, 2]) if random.random() < R else t[2]
    return 4
