from pathlib import Path

from src.in_the_wild import METADATA_FILE, load_metadata

METADATA = """file,speaker,label
0.wav,Alec Guinness,spoof
1.wav,Barack Obama,bona-fide
"""


def test_load_metadata(tmp_path: Path) -> None:
    (tmp_path / METADATA_FILE).write_text(METADATA)

    df = load_metadata(tmp_path)

    assert list(df["speaker"]) == ["Alec Guinness", "Barack Obama"]
    assert list(df["label"]) == ["spoof", "bonafide"]
    assert df["path"][1] == tmp_path / "1.wav"
