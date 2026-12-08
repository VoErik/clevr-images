"""CLEVR image generation with Blender (Cycles) and a rule language for classes and constraints."""

__version__ = "0.3.0"


def main() -> None:
    from .cli import main as cli_main

    cli_main()
