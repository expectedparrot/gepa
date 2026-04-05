"""EDSL-backed LM that satisfies GEPA's LanguageModel protocol.

Uses EDSL's QuestionFreeText + Jobs pipeline instead of LiteLLM for
LLM calls.  EDSL provides built-in caching, rate-limiting, and
parallelism.

Usage::

    from gepa.edsl_lm import EDSLLM

    lm = EDSLLM("gpt-4o", temperature=0.7)
    response: str = lm("Solve this problem...")

    # Also works with chat messages (OpenAI format)
    response = lm([{"role": "user", "content": "Hello"}])

    # Drop-in replacement for gepa.lm.LM
    from gepa import optimize
    optimize(..., reflection_lm=lm)
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class EDSLLM:
    """A language model wrapper using EDSL's QuestionFreeText pipeline.

    Conforms to the :class:`~gepa.proposer.reflective_mutation.base.LanguageModel`
    protocol, so it can be used anywhere GEPA expects a ``LanguageModel``.

    Args:
        model_name: EDSL model identifier, e.g. ``"gpt-4o"`` or ``"claude-sonnet-4-6"``.
        temperature: Sampling temperature.
        cache: Whether to cache EDSL results. Set to ``False`` when the
            caller needs stochastic (non-deterministic) responses across
            repeated calls with the same prompt — e.g. GEPA's reflective
            mutation loop, where seeing varied outputs is essential for
            proposing diverse candidates.  Defaults to ``True``.
            When ``False``, both the local EDSL cache and the Expected
            Parrot server-side remote cache are disabled.
        **kwargs: Extra keyword arguments forwarded to ``edsl.Model``.
    """

    def __init__(
        self,
        model_name: str,
        temperature: float | None = None,
        cache: bool = True,
        **kwargs: Any,
    ):
        from edsl import Model

        model_kwargs: dict[str, Any] = {}
        if temperature is not None:
            model_kwargs["temperature"] = temperature
        model_kwargs.update(kwargs)
        self.model = Model(model_name, **model_kwargs)
        self.model_name = model_name
        self.cache = cache
        # When local cache is disabled, also disable the Expected Parrot
        # server-side remote cache.  Without this, repeated calls with the
        # same prompt return identical cached results even with cache=False,
        # because EDSL's remote cache is a separate layer.
        self.disable_remote_cache = not cache

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        from edsl import Agent, QuestionFreeText, Scenario

        if isinstance(prompt, str):
            q = QuestionFreeText(
                question_name="response",
                question_text=prompt,
            )
            results = q.by(self.model).run(
                disable_remote_inference=False,
                progress_bar=False,
                cache=self.cache,
                disable_remote_cache=self.disable_remote_cache,
            )
            return results.select("answer.response").first()

        # Messages-list format (used when images are present in GEPA)
        system_parts: list[str] = []
        text_parts: list[str] = []
        image_data_uris: list[str] = []

        for msg in prompt:
            if msg["role"] == "system":
                system_parts.append(msg["content"])
                continue
            content = msg["content"]
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        text_parts.append(part["text"])
                    elif part.get("type") == "image_url":
                        image_data_uris.append(part["image_url"]["url"])

        user_text = "\n".join(text_parts)

        if image_data_uris:
            scenario_data, image_refs = _build_image_scenario(image_data_uris)
            question_text = user_text + "\n" + "\n".join(image_refs)
            q = QuestionFreeText(
                question_name="response",
                question_text=question_text,
            )
            job = q.by(self.model).by(Scenario(scenario_data))
        else:
            q = QuestionFreeText(
                question_name="response",
                question_text=user_text,
            )
            job = q.by(self.model)

        if system_parts:
            job = job.by(Agent(instruction="\n".join(system_parts)))

        results = job.run(
            disable_remote_inference=False,
            progress_bar=False,
            cache=self.cache,
            disable_remote_cache=self.disable_remote_cache,
        )
        return results.select("answer.response").first()

    def batch_complete(
        self,
        messages_list: list[list[dict[str, Any]]],
        max_workers: int = 10,
        **kwargs: Any,
    ) -> list[str]:
        """Run multiple completions in parallel using EDSL's ScenarioList.

        EDSL handles parallelism, rate-limiting, and caching natively.

        Args:
            messages_list: List of message lists, one per request.
            max_workers: Unused (EDSL manages its own concurrency), kept
                for interface compatibility with :class:`gepa.lm.LM`.
            **kwargs: Ignored, kept for interface compatibility.

        Returns:
            List of response strings, one per input.
        """
        from edsl import Agent, QuestionFreeText, Scenario, ScenarioList

        # Extract system and user parts from each message list
        parsed = [_parse_messages(msgs) for msgs in messages_list]
        scenarios = ScenarioList([Scenario({"prompt_text": p["user_text"]}) for p in parsed])
        q = QuestionFreeText(
            question_name="response",
            question_text="{{ prompt_text }}",
        )
        job = q.by(self.model).by(scenarios)

        # If all messages share the same system prompt, use a single Agent
        system_prompts = {p["system_text"] for p in parsed if p["system_text"]}
        if len(system_prompts) == 1:
            job = job.by(Agent(instruction=system_prompts.pop()))

        results = job.run(
            disable_remote_inference=False,
            progress_bar=False,
            cache=self.cache,
            disable_remote_cache=self.disable_remote_cache,
        )
        return results.select("answer.response").to_list()

    def __repr__(self) -> str:
        return f"EDSLLM(model_name={self.model_name!r})"


def _build_image_scenario(
    data_uris: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Convert data URIs to EDSL FileStore objects in a Scenario dict.

    Returns:
        A tuple of (scenario_data, image_template_refs) where
        image_template_refs are Jinja2 references like ``{{ image_0 }}``.
    """
    from edsl import FileStore

    scenario_data: dict[str, Any] = {}
    refs: list[str] = []
    for i, uri in enumerate(data_uris):
        key = f"image_{i}"
        # Parse "data:image/png;base64,iVBOR..."
        _, rest = uri.split(":", 1)
        mime_and_enc, b64_data = rest.split(",", 1)
        mime_type = mime_and_enc.split(";")[0]
        suffix = mime_type.split("/")[1]
        scenario_data[key] = FileStore(
            path=None,
            base64_string=b64_data,
            mime_type=mime_type,
            suffix=suffix,
        )
        refs.append("{{ " + key + " }}")
    return scenario_data, refs


def _parse_messages(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Parse an OpenAI-format messages list into system and user text."""
    system_parts: list[str] = []
    user_parts: list[str] = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, list):
            content = "\n".join(p["text"] for p in content if p.get("type") == "text")
        if msg["role"] == "system":
            system_parts.append(content)
        else:
            user_parts.append(content)
    return {
        "system_text": "\n".join(system_parts),
        "user_text": "\n".join(user_parts),
    }
