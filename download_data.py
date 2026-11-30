"""Download the movie dataset used for this project.

Project by Varad Kulkarni
Certificate Program in Business Analytics in Gen and Agentic AI
"""

from pathlib import Path
from urllib.request import urlopen


DATA_URL = (
    "https://gist.githubusercontent.com/jheer/"
    "4dee9b65d5f4cab64235e28d0e4010dc/raw/movies.csv"
)
DEFAULT_DESTINATION = Path(__file__).resolve().parent / "data" / "movies_project.csv"


def download_dataset(destination: Path = DEFAULT_DESTINATION) -> Path:
    """Download the movie CSV unless a local copy already exists."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Dataset already exists: {destination}")
        return destination

    print(f"Downloading the public movie dataset to {destination} ...")
    with urlopen(DATA_URL, timeout=30) as response:  # noqa: S310 - fixed public dataset URL
        content = response.read()
    if not content.startswith(b"Title,") or len(content) < 1000:
        raise RuntimeError("The download did not look like the expected movie CSV.")
    destination.write_bytes(content)
    print(f"Downloaded {len(content):,} bytes.")
    return destination


if __name__ == "__main__":
    download_dataset()
