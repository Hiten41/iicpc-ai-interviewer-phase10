"""Recover the pinned official starter kit from an already verified notebook."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .check_notebook import check, release
else:
    from check_notebook import check, release


def extract(destination):
    payload = release.embedded(check())
    with ZipFile(io.BytesIO(payload)) as package:
        original = package.read("starter.zip")
    destination.mkdir(parents=True, exist_ok=False)
    with ZipFile(io.BytesIO(original)) as kit:
        kit.extractall(destination)
    print((destination / "starter-kit").resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    extract(parser.parse_args().destination)
