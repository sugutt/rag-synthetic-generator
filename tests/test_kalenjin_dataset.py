from pathlib import Path

from rag_synth.kalenjin_dataset import load_kalenjin_chunks


def test_load_kalenjin_chunks_from_split_folders(tmp_path: Path):
    train_dir = tmp_path / "snapshots" / "abc" / "train"
    train_dir.mkdir(parents=True)
    (train_dir / "part.csv").write_text(
        "actual_sentence,domain,translatedText\nChamgei,greetings,Hello\n",
        encoding="utf-8",
    )

    chunks = load_kalenjin_chunks(tmp_path)

    assert len(chunks) == 1
    assert chunks[0].metadata["split"] == "train"
    assert chunks[0].metadata["domain"] == "greetings"
    assert "Kalenjin sentence: Chamgei" in chunks[0].text
