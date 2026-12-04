"""
Short disease explanation and cure from an open-source LLM, run locally with Ollama.

Only a disease name found by our CNN goes into the prompt, never text typed
by the user. Answers are kept in memory, so each disease is asked only once.
"""
import json
import threading
from urllib.parse import quote_plus

import requests


class AdviceError(Exception):
    """The LLM could not give a usable answer."""


class OllamaAdvisor:
    PROMPT = (
        "You are a plant doctor helping small farmers.\n"
        "The plant is: {crop}\n"
        "The disease is: {disease}\n\n"
        "Answer in simple English that a farmer can understand.\n"
        "Return ONLY a JSON object with these keys:\n"
        '"about": 2 short sentences. What this disease is and what causes it.\n'
        '"cure": a list of up to 4 short steps to treat it. Natural methods first, '
        "then chemical ones by active ingredient (no brand names).\n"
        '"prevention": a list of up to 3 short tips to stop it coming back.\n'
        "Do not give doses. Do not add any other keys."
    )

    def __init__(self, url: str, model: str, timeout: int = 120):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()

    @staticmethod
    def readable(label: str) -> tuple[str, str]:
        """'Tomato___Early_blight' -> ('Tomato', 'Early blight')"""
        crop, _, disease = label.partition("___")
        return crop.replace("_", " "), (disease or crop).replace("_", " ")

    def is_available(self) -> bool:
        try:
            return requests.get(f"{self.url}/api/tags", timeout=2).ok
        except requests.RequestException:
            return False

    def get_advice(self, label: str) -> dict:
        with self._lock:
            if label in self._cache:
                return self._cache[label]

        crop, disease = self.readable(label)
        data = self._ask(self.PROMPT.format(crop=crop, disease=disease))

        advice = {
            "about": str(data.get("about", "")).strip(),
            "cure": self._clean_list(data.get("cure"))[:4],
            "prevention": self._clean_list(data.get("prevention"))[:3],
            # Built by us, not by the LLM, so the link always works
            "learn_more": "https://www.google.com/search?q=" + quote_plus(f"{crop} {disease} treatment"),
            "model": self.model,
        }
        if not advice["about"] and not advice["cure"]:
            raise AdviceError("LLM gave an empty answer")

        with self._lock:
            self._cache[label] = advice
        return advice

    def _ask(self, prompt: str) -> dict:
        try:
            resp = requests.post(
                f"{self.url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.2},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return json.loads(resp.json()["response"])
        except requests.RequestException as exc:
            raise AdviceError(f"Could not reach Ollama at {self.url}: {exc}") from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise AdviceError(f"LLM answer was not valid JSON: {exc}") from exc

    @staticmethod
    def _clean_list(value) -> list[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        return [str(v).strip() for v in value if str(v).strip()]
