"""CLEVR-Hans dataset generation with Blender (Cycles) and a rule language for classes."""

__version__ = "0.2.0"


def main() -> None:
    from .cli import main as cli_main

    cli_main()
