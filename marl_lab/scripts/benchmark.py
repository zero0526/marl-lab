"""Benchmark command entry point."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark environment and algorithm combinations")
    parser.add_argument("--config", default="marl_lab/configs/experiment/compare_tag_arena.yaml")
    args = parser.parse_args()
    raise SystemExit(f"Benchmark use case is not configured yet (config: {args.config})")


if __name__ == "__main__":
    main()
