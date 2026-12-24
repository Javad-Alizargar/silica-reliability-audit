"""Retrieve the cited publisher workbook and verify its exact released bytes."""
from pathlib import Path
from hashlib import sha256
from urllib.request import Request, urlopen

URL = "https://ndownloader.figshare.com/files/40837010"
DOI = "10.1021/acsnano.2c11968.s003"
SHA256 = "cb637a97a24166d13492a22102c913e45a3e868fab52a56f9fb97202552dfd87"
SIZE = 796716
DESTINATION = Path(__file__).resolve().parent / "nn2c11968_si_003.xlsx"


def main():
    if DESTINATION.exists():
        data = DESTINATION.read_bytes()
    else:
        request = Request(URL, headers={"User-Agent": "NanoReliabilityReproduction/1.0"})
        with urlopen(request, timeout=60) as response:
            data = response.read(SIZE + 1)
    if len(data) != SIZE or sha256(data).hexdigest() != SHA256:
        raise ValueError("Publisher workbook does not match the recorded size/SHA256")
    if not DESTINATION.exists():
        DESTINATION.write_bytes(data)
    print(f"Verified {DESTINATION.name}: {SIZE} bytes; DOI {DOI}; CC BY-NC 4.0")


if __name__ == "__main__":
    main()
