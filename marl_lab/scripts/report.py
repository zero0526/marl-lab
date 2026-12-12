"""Learning-curve report command entry point."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Build learning-curve reports")
    parser.add_argument("input", nargs="?", default="runs")
    args = parser.parse_args()
    raise SystemExit(f"Report pipeline is not configured yet (input: {args.input})")


if __name__ == "__main__":
    main()
