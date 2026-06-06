from rag_synth.language_detection import detect_translation_language, relabel_translation_records


def test_detect_translation_language_english():
    language, confidence, signals = detect_translation_language(
        "What are some stories or experiences you have heard about this item?"
    )

    assert language == "en"
    assert confidence > 0
    assert signals["english_hits"] > signals["swahili_hits"]


def test_detect_translation_language_swahili():
    language, confidence, signals = detect_translation_language(
        "ni kichujio gani cha msongamano wa upande wowote"
    )

    assert language == "sw"
    assert confidence > 0
    assert signals["swahili_hits"] > signals["english_hits"]


def test_relabel_translation_records_preserves_original_label():
    records, summary = relabel_translation_records(
        [{"english": "kwa nini watu wanafanya hivi?", "kalenjin": "example"}]
    )

    assert records[0]["translation_language"] == "sw"
    assert records[0]["metadata"]["original_translation_label"] == "english"
    assert summary["sw"] == 1
