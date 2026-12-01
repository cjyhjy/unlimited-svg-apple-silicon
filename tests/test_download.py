import hashlib
import importlib
from pathlib import Path


def test_recover_corrupt_resumed_range(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    downloader = importlib.import_module("fetch_weights")
    payload = b"abcdefgh"
    monkeypatch.setattr(downloader, "SIZE", len(payload))
    monkeypatch.setattr(downloader, "CHUNK", 4)
    monkeypatch.setattr(downloader, "SHA256", hashlib.sha256(payload).hexdigest())
    parts = tmp_path / "ranges"
    parts.mkdir()
    (parts / "0").write_bytes(b"bad!")
    requests = []

    def retrieve(cmd):
        first, last = map(int, cmd[cmd.index("--range") + 1].split("-"))
        Path(cmd[cmd.index("-o") + 1]).write_bytes(payload[first : last + 1])
        requests.append(first)
        return b"206"

    monkeypatch.setattr(downloader.subprocess, "check_output", retrieve)
    downloader.install(tmp_path, 1)
    assert (tmp_path / downloader.WEIGHT).read_bytes() == payload
    assert requests == [4, 0, 4]
    downloader.install(tmp_path, 1)
    assert requests == [4, 0, 4]
