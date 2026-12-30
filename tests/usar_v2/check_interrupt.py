"""Reuse the SIGINT protocol against a fresh V2 E3 CPU study."""

from experiment import load

if __name__ == "__main__":
    load("check_interrupt").main()
