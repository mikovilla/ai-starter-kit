"""Command-line interface for ai-starter-kit.

Usage:
    ai-starter-kit list
    ai-starter-kit new <template> [--dest DIR]
"""
import shutil
from pathlib import Path

import click

TEMPLATES_DIR = Path(__file__).parent / "templates"


def _available_templates():
    if not TEMPLATES_DIR.exists():
        return []
    return sorted(p.name for p in TEMPLATES_DIR.iterdir() if p.is_dir())


@click.group()
@click.version_option()
def main():
    """ai-starter-kit: boilerplates for learning deep deep learning."""


@main.command("list")
def list_templates():
    """List all available starter templates."""
    templates = _available_templates()
    if not templates:
        click.echo("No templates found.")
        return
    click.echo("Available templates:")
    for name in templates:
        click.echo(f"  - {name}")


@main.command("new")
@click.argument("template")
@click.option("--dest", "-d", default=".", help="Destination directory.")
def new_project(template, dest):
    """Copy a starter TEMPLATE into DEST (defaults to current directory)."""
    src = TEMPLATES_DIR / template
    if not src.exists():
        click.echo(f"Template '{template}' not found. Run 'ai-starter-kit list' to see options.")
        raise SystemExit(1)

    dest_path = Path(dest) / template
    if dest_path.exists():
        click.echo(f"Destination '{dest_path}' already exists.")
        raise SystemExit(1)

    shutil.copytree(src, dest_path)
    click.echo(f"Created '{dest_path}' from template '{template}'.")


if __name__ == "__main__":
    main()
