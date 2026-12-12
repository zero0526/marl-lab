"""Replay viewer command entry point."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a saved evaluation replay")
    parser.add_argument("replay", nargs="?", default="replays/latest.npz")
    args = parser.parse_args()
    raise SystemExit(f"Replay player is not configured yet (replay: {args.replay})")


if __name__ == "__main__":
    main()
