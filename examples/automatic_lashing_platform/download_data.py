"""Download the ALP datasets from their pinned Zenodo release."""

import hashlib
import urllib.request
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile

RELEASE_URL = "https://zenodo.org/records/17812362/files"
DATA_FILES = {
    "alp_sim_data.parquet": "e8fb5409de5821cac2f4378754fe7843",
    "alp_sim_data_containerweight.parquet": "673a48678417024873d8882101565831",
    "alp_sim_data_p_accumulator.parquet": "e1056e5dce6479d45df564491bfb5e84",
    "alp_sim_data_temperature.parquet": "debfe61bd9d3469fd52122845d2ca933",
}


def download_file(destination: Path, expected_md5: str) -> None:
    if destination.is_file():
        with destination.open("rb") as existing:
            digest = hashlib.file_digest(
                existing, lambda: hashlib.md5(usedforsecurity=False)
            )
        if digest.hexdigest() == expected_md5:
            print(f"Already verified: {destination.name}")
            return

    print(f"Downloading {destination.name}...", flush=True)
    url = f"{RELEASE_URL}/{destination.name}"
    digest = hashlib.md5(usedforsecurity=False)
    with NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".part",
        delete_on_close=False,
    ) as staged:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed Zenodo HTTPS origin
            while chunk := response.read(1024 * 1024):
                staged.write(chunk)
                digest.update(chunk)

        actual_md5 = digest.hexdigest()
        if actual_md5 != expected_md5:
            msg = f"MD5 mismatch: expected {expected_md5}, got {actual_md5}"
            raise ValueError(msg)
        staged.close()  # Windows requires the file to be closed before renaming.
        Path(staged.name).replace(destination)


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(exist_ok=True)
    for filename, md5 in DATA_FILES.items():
        try:
            download_file(data_dir / filename, md5)
        except (OSError, HTTPException, ValueError) as error:
            raise SystemExit(
                f"Could not download {filename}: {error}"
            ) from None


if __name__ == "__main__":
    main()
