import json

from openai import OpenAI
from tenacity import Retrying, retry, stop_after_attempt, wait_exponential

from rag_synth.config import Settings
from rag_synth.schemas import Chunk, DatasetRow, SeedQuery


class DeepSeekGenerator:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            timeout=settings.deepseek_timeout,
            max_retries=0,
        )

    @retry(wait=wait_exponential(multiplier=1, min=2, max=30), stop=stop_after_attempt(4))
    def generate_seed_queries(self, chunk: Chunk, n: int = 3) -> list[str]:
        prompt = (
            "Create concise user search queries that would retrieve the passage below. "
            f"Return JSON with a `queries` array containing exactly {n} strings.\n\n"
            f"PASSAGE:\n{chunk.text[:3500]}"
        )
        message = self._complete_json(prompt)
        queries = json.loads(message).get("queries", [])
        return [str(query).strip() for query in queries if str(query).strip()][:n]

    @retry(wait=wait_exponential(multiplier=1, min=2, max=30), stop=stop_after_attempt(4))
    def generate_row(self, seed: SeedQuery, contexts: list[Chunk]) -> DatasetRow:
        context_text = "\n\n".join(
            f"[context_{index + 1} source={chunk.source}]\n{chunk.text}"
            for index, chunk in enumerate(contexts)
        )
        prompt = (
            "Generate one high-quality supervised fine-tuning row for a RAG assistant. "
            "Use only the supplied contexts. Return JSON with keys prompt, answer, score, metadata. "
            "The answer should be grounded and useful.\n\n"
            f"SEED QUERY:\n{seed.query}\n\nCONTEXTS:\n{context_text}"
        )
        payload = json.loads(self._complete_json(prompt))
        return DatasetRow(
            id=f"{seed.id}:{abs(hash(payload.get('prompt', seed.query)))}",
            prompt=str(payload["prompt"]).strip(),
            answer=str(payload["answer"]).strip(),
            contexts=contexts,
            source_query_id=seed.id,
            score=float(payload.get("score", 0.0)),
            metadata=dict(payload.get("metadata", {})),
        )

    def _complete_json(self, prompt: str) -> str:
        for attempt in Retrying(
            wait=wait_exponential(multiplier=2, min=2, max=60),
            stop=stop_after_attempt(self.settings.deepseek_retries),
            reraise=True,
        ):
            with attempt:
                return self._complete_json_once(prompt)
        raise RuntimeError("DeepSeek retry loop exited without a response")

    def _complete_json_once(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.settings.deepseek_model,
            messages=[
                {"role": "system", "content": "You return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("DeepSeek returned an empty response")
        return content

    def complete_json(self, prompt: str) -> dict:
        return json.loads(self._complete_json(prompt))
