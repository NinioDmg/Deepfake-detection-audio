from pathlib import Path

from src.asvspoof import PROTOCOL_DIR, SPLITS, load_protocol

PROTOCOL = """LA_0079 LA_T_1138215 - - bonafide
LA_0079 LA_T_1004644 - A01 spoof
"""


def test_load_protocol(tmp_path: Path) -> None:
    protocol_path = tmp_path / PROTOCOL_DIR / SPLITS["train"][1]
    protocol_path.parent.mkdir()
    protocol_path.write_text(PROTOCOL)

    df = load_protocol(tmp_path, "train")

    assert list(df["file"]) == ["LA_T_1138215", "LA_T_1004644"]
    assert list(df["attack"]) == ["bonafide", "A01"]
    assert list(df["label"]) == ["bonafide", "spoof"]
    assert set(df["split"]) == {"train"}
    assert df["path"][0] == tmp_path / "ASVspoof2019_LA_train" / "flac" / "LA_T_1138215.flac"
