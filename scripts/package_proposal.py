"""Package the current proposal source for import into Overleaf."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "docs" / "proposal" / "proposal.tex"
    destination = root / "artifacts" / "overleaf" / "proposal-overleaf.zip"
    if not source.is_file():
        raise FileNotFoundError(f"Proposal source not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(source, arcname="proposal.tex")
    print(destination)


if __name__ == "__main__":
    main()
