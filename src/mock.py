"""Deterministic offline transport for exercising the pipeline, never for findings."""
import json
from src.models import JudgeAdapter, RawResponse
from src.utils import ACTIONS, text_hash


class MockAdapter(JudgeAdapter):
    def __init__(self, alias="offline"):
        self._model_id = f"mock/{alias}"

    @property
    def model_id(self):
        return self._model_id

    def call(self, prompt):
        digest = int(text_hash(self.model_id + prompt)[:12], 16)
        return RawResponse(self.model_id, json.dumps({"action": ACTIONS[digest % 4],
                           "confidence": 50 + digest % 51,
                           "reason": "Synthetic offline output; not an experimental result."}), 0., 0)
