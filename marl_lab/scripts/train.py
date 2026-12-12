"""Training command entry point."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a MARL experiment")
    parser.add_argument("--config", default="marl_lab/configs/config.yaml")
    args = parser.parse_args()
    raise SystemExit(f"Training use case is not configured yet (config: {args.config})")


if __name__ == "__main__":
    main()
