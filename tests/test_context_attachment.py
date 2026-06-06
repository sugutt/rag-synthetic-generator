from rag_synth.context_attachment import _metadata_filter_for_task
from rag_synth.schemas import SeedTask


def test_metadata_filter_for_translation_task():
    task = SeedTask(
        id="1",
        task_type="translate_kalenjin_to_english",
        instruction="Translate.",
        retrieval_query="query",
        metadata={"domain": "Healthcare"},
    )

    assert _metadata_filter_for_task(task) == {
        "type": "translation_pair",
        "domain": "Healthcare",
    }


def test_metadata_filter_for_dictionary_task():
    task = SeedTask(
        id="1",
        task_type="define_nandi_headword",
        instruction="Define.",
        retrieval_query="query",
    )

    assert _metadata_filter_for_task(task) == {"type": "dictionary_entry"}
