"""The ONLY file in this package that imports LangChain.

Everything else takes a StructuredChat. That boundary is enforced by a
subprocess test in tests/test_core_is_light.py, and it is what lets the reader,
the verifier, and the whole pipeline be tested with no network and no key.

Imports are function-local so that importing visual_verify.agent does not drag
LangChain in. The boundary test checks exactly that.
"""

import base64
import logging
import os
import threading
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from visual_verify.config import DEFAULT_VERIFIER_KEY_COOLDOWN_S, Settings

S = TypeVar("S", bound=BaseModel)

logger = logging.getLogger(__name__)

# Environment variable each provider's client library reads for its key.
# `openai_compatible` is deliberately absent: its key is per role, because the
# reader and the verifier are expected to sit behind DIFFERENT gateways.
_KEY_VAR = {"openai": "OPENAI_API_KEY", "google": "GOOGLE_API_KEY"}

# Any OpenAI-shaped endpoint: OpenRouter, Groq, Together, DeepSeek, a local
# vLLM or Ollama. Served by langchain_openai with a base_url, so it adds no
# dependency. This is what makes the vendor an environment variable instead of
# a code change, which matters because pillar 3 rests on the reader and the
# verifier coming from different model families and a single-vendor outage
# would otherwise force them onto one.
COMPATIBLE = "openai_compatible"

PROVIDERS = (*sorted(_KEY_VAR), COMPATIBLE)


def _role_var(role: str, suffix: str) -> str:
    return f"VVRAG_{role.upper()}_{suffix}"


def endpoint_label(base_url: str) -> str:
    """The host of `base_url`, used in the model id.

    The id goes into the response cache key, so two gateways serving the same
    model NAME must not collide: they are different weights behind an identical
    string, and a cache hit across them would attribute one vendor's answer to
    another. The host disambiguates them and stays readable in a cache path,
    which a full URL with a key in it would not.
    """
    from urllib.parse import urlparse

    parsed = urlparse(base_url)
    return parsed.netloc or parsed.path.strip("/") or base_url


def model_family(model: str) -> str:
    """The bare model name, with any vendor routing prefix stripped.

    Gateways address a model as `<vendor>/<name>`: OpenRouter serves gpt-4o as
    `openai/gpt-4o`. The model id built below keeps the endpoint host so that a
    response cache cannot confuse two gateways, and that is correct for a CACHE
    KEY and wrong for an IDENTITY TEST. `openai:gpt-4o` and
    `openrouter.ai:openai/gpt-4o` are different strings naming one model, so an
    independence check comparing ids alone lets gpt-4o grade its own output
    while /health displays two different-looking names. Comparing families
    catches that pair.

    Deliberately conservative. It cannot see that `gpt-4o` and
    `gpt-4o-2024-08-06` are the same weights, or that two gateways both serving
    `llama-4-scout` are one model. Those remain possible and undetectable here;
    see test_two_gateways_serving_the_same_model_name_are_not_the_same_model.
    """
    return model.rsplit("/", 1)[-1].strip().lower()


def model_id(provider: str, model: str, base_url: str | None) -> str:
    """The identity answer() compares and the cache keys on.

    Kept as a free function so `Settings` can be turned into an id without
    building a client, which needs LangChain installed and a key present.
    """
    if provider == COMPATIBLE and base_url:
        return f"{endpoint_label(base_url)}:{model}"
    return f"{provider}:{model}"


class UnknownProvider(RuntimeError):
    """Provider string is not one this project supports."""


class MissingApiKey(RuntimeError):
    """The provider's key variable is unset."""


def _is_rate_limit(exc: Exception) -> bool:
    """True for a 429 from the openai SDK that langchain_openai raises through.

    Import is function-local like every other client import in this file: this
    check must work whether or not `openai` happens to be installed under
    whatever provider is active, and it must not become the thing that drags
    the dependency into a process that never configured a compatible endpoint.
    """
    try:
        from openai import RateLimitError
    except ImportError:  # pragma: no cover - openai ships with langchain_openai
        RateLimitError = ()  # type: ignore[assignment]
    if isinstance(exc, RateLimitError):
        return True
    return getattr(exc, "status_code", None) == 429


def _cooldown_seconds(exc: Exception, default: float) -> float:
    """How long to avoid the key that just raised `exc`.

    Groq sends a `Retry-After` header on its 429s; trust it when present
    instead of `default`, since it reports the ACTUAL window remaining rather
    than a guess. httpx lower-cases header names, so this reads
    "retry-after" regardless of what the server sent it as. `default` comes
    from VVRAG_VERIFIER_KEY_COOLDOWN_S (see config.py) for the case where no
    header is sent at all.
    """
    response = getattr(exc, "response", None)
    header = getattr(response, "headers", {}).get("retry-after") if response is not None else None
    if header:
        try:
            return max(float(header), 1.0)
        except ValueError:
            pass
    return default


def _retrying():
    """tenacity.Retrying that backs off on a transient failure but lets a
    RateLimitError through on the first attempt, unbackedoff.

    langchain's own `with_retry` only accepts a tuple of types TO retry
    (`retry_if_exception_type`), which has no way to express "everything
    except RateLimitError" — that predicate needs tenacity's
    `retry_if_not_exception_type` directly. Measured live against Groq's real
    30 RPM limit: routing a 429 through the default retry-on-Exception
    behavior burns up to 3 same-key backoff attempts (~1-10s of jitter each)
    before it ever reaches structured()'s except block, so key rotation only
    fired once a free-tier key's rate-limit window had already outlasted that
    whole wait. Excluding RateLimitError here sends it to `except` on attempt
    one, so rotation onto a fresh key happens immediately instead.
    """
    from tenacity import (
        Retrying,
        retry_if_not_exception_type,
        stop_after_attempt,
        wait_exponential_jitter,
    )

    try:
        from openai import RateLimitError
    except ImportError:  # pragma: no cover - openai ships with langchain_openai
        RateLimitError = ()  # type: ignore[assignment]
    return Retrying(
        retry=retry_if_not_exception_type(RateLimitError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(),
        reraise=True,
    )


class LangChainChat:
    """StructuredChat backed by a LangChain chat model."""

    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_keys: list[str] | None = None,
        key_cooldown_s: float = DEFAULT_VERIFIER_KEY_COOLDOWN_S,
    ) -> None:
        self._model_id = model_id(provider, model, base_url)
        self._provider = provider
        self._model = model
        self._base_url = base_url
        # api_keys is the Groq-rotation pool (verifier only, see make_chat); a
        # bare api_key is the single-key path every other caller still uses.
        # Normalized to one list so structured() has one rotation code path
        # regardless of which one was given, even though a length-1 pool never
        # actually rotates.
        self._api_keys = list(api_keys) if api_keys else [api_key]
        self._key_index = 0
        # Key index -> time.monotonic() deadline before which that key is
        # known to be rate-limited. Lives on the instance, not a module
        # global, because Resources.build() constructs exactly one
        # LangChainChat per role for the process lifetime (api/resources.py),
        # so this state already survives across every request without one.
        self._cooldowns: dict[int, float] = {}
        self._key_cooldown_s = key_cooldown_s
        self._lock = threading.Lock()
        self._llm = self._build_llm(self._api_keys[0])

    def _build_llm(self, api_key: str | None):
        provider, model, base_url = self._provider, self._model, self._base_url
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model, temperature=0)
        elif provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=model, temperature=0)
        elif provider == COMPATIBLE:
            from langchain_openai import ChatOpenAI

            # Same client class as "openai", pointed elsewhere. The gateway has
            # to speak the OpenAI chat-completions shape, because structured()
            # sends the page as an OpenAI-style image_url content block and
            # relies on with_structured_output, which needs tool calling or a
            # native JSON-schema mode. A gateway lacking either degrades to
            # prompt-and-parse, which is the correctly-shaped wrong output this
            # whole layer exists to prevent. Pick a vision model that supports
            # tools, and confirm it on a real call rather than assuming.
            return ChatOpenAI(model=model, temperature=0, base_url=base_url, api_key=api_key)
        else:  # pragma: no cover - guarded by make_chat
            raise UnknownProvider(provider)

    def _key_label(self, index: int) -> str:
        # Position only, never the secret itself: this string reaches logs.
        return f"key {index + 1}/{len(self._api_keys)}"

    def _mark_rate_limited(self, index: int, exc: Exception) -> None:
        cooldown = _cooldown_seconds(exc, self._key_cooldown_s)
        self._cooldowns[index] = time.monotonic() + cooldown
        logger.warning(
            "verifier %s rate-limited, cooling for %.0fs", self._key_label(index), cooldown
        )

    def _pick_key(self, exclude: int) -> int:
        """The best key to use next: the first non-cooling key walking
        forward round-robin from `exclude`, so load still spreads evenly
        across the pool instead of hammering key 1 whenever it is free.
        Falls back to whichever key frees up soonest if every key is
        cooling, since a real request is going to fail anyway and the
        soonest-to-clear key gives it the best chance.
        """
        now = time.monotonic()
        n = len(self._api_keys)
        order = [(exclude + 1 + i) % n for i in range(n)] if n > 1 else [exclude]
        for index in order:
            if self._cooldowns.get(index, 0.0) <= now:
                return index
        return min(order, key=lambda i: self._cooldowns.get(i, 0.0))

    def _rotate_key(self, exc: Exception | None = None) -> None:
        if exc is not None:
            self._mark_rate_limited(self._key_index, exc)
        self._key_index = self._pick_key(exclude=self._key_index)
        self._llm = self._build_llm(self._api_keys[self._key_index])

    def _checkout(self) -> tuple[int, object]:
        """Claim a key for THIS call: rotate the shared cursor first if it
        is currently on a cooling key, then snapshot (index, llm) under the
        lock so a concurrent call rotating the cursor afterward cannot
        change what this call believes it is using."""
        with self._lock:
            if self._cooldowns.get(self._key_index, 0.0) > time.monotonic():
                self._rotate_key()
            return self._key_index, self._llm

    def _report_failure(self, key_index: int, exc: Exception) -> tuple[int, object]:
        """Cool the key THIS call actually used -- `key_index`, captured by
        `_checkout` at the start of this call -- never `self._key_index`,
        which a concurrent call may have moved on to something else by now.
        Also advances the shared cursor, so other threads benefit from what
        this call just learned, but this call's own next attempt uses the
        value returned here, not whatever the shared cursor does
        afterward."""
        with self._lock:
            self._mark_rate_limited(key_index, exc)
            next_index = self._pick_key(exclude=key_index)
            self._key_index = next_index
            self._llm = self._build_llm(self._api_keys[next_index])
            return next_index, self._llm

    @property
    def model_id(self) -> str:
        return self._model_id

    def structured(self, prompt: str, image_paths: list[Path], schema: type[S]) -> S:
        content: list[dict] = [{"type": "text", "text": prompt}]
        # One block per page, in the order given. The prompt numbers the pages
        # in that same order, so a reordering here would leave the model
        # describing page 8 while the text calls it page 7, and nothing about
        # the response would look wrong.
        for image_path in image_paths:
            encoded = base64.b64encode(Path(image_path).read_bytes()).decode()
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}
            )
        messages = [{"role": "user", "content": content}]

        # Each call keeps its OWN key handle from here on, captured under a
        # lock so a concurrent call rotating the shared cursor cannot change
        # what THIS call believes it is using (see _checkout/_report_failure).
        key_index, llm = self._checkout()

        # One attempt per key in the pool. A 429 rotates to the next
        # non-cooling Groq key and retries the SAME request; anything else
        # (schema-invalid, timeout) is left to with_retry below and never
        # rotates a key, because those are not the failure a second account
        # fixes. The last key's exception propagates rather than being
        # swallowed, so a pool that is entirely rate-limited still fails
        # loudly instead of returning nothing.
        for attempt in range(len(self._api_keys)):
            # with_structured_output is why LangChain earns its weight here:
            # one call gives schema-validated output on both providers, so a
            # malformed response raises instead of parsing into something
            # plausible. _retrying() covers a transient schema-invalid
            # response, which spec section 10 requires, while letting a
            # RateLimitError skip its backoff (see _retrying's docstring). It
            # retries and then raises: it never coerces a bad response into a
            # valid-looking object, because a silently mis-parsed claim list is
            # the failure this whole layer exists to stop.
            chain = llm.with_structured_output(schema)
            try:
                return _retrying()(chain.invoke, messages)
            except Exception as exc:
                is_last = attempt == len(self._api_keys) - 1
                if is_last or not _is_rate_limit(exc):
                    raise
                key_index, llm = self._report_failure(key_index, exc)
        raise AssertionError("unreachable: loop above always returns or raises")  # pragma: no cover


def make_chat(role: str, settings: Settings) -> LangChainChat:
    """Build the reader's or the verifier's client. role is 'reader' or 'verifier'."""
    if role == "reader":
        provider, model = settings.reader_provider, settings.reader_model
    elif role == "verifier":
        provider, model = settings.verifier_provider, settings.verifier_model
    else:
        raise ValueError(f"role must be 'reader' or 'verifier', got {role!r}")

    if provider not in PROVIDERS:
        raise UnknownProvider(
            f"{_role_var(role, 'PROVIDER')} is {provider!r}; expected one of {list(PROVIDERS)}"
        )

    base_url = settings.reader_base_url if role == "reader" else settings.verifier_base_url

    if provider != COMPATIBLE and base_url:
        # Refused rather than ignored. `openai` plus a base_url reads as "use my
        # gateway", and the branch below would build a plain ChatOpenAI without
        # it: every call would go to api.openai.com billed to a key the operator
        # believed unused, or fail 401 with a message naming OPENAI_API_KEY and
        # never mentioning the endpoint that was discarded. model_id drops the
        # base_url for these providers too, so /health would show `openai:gpt-4o`
        # and look correct.
        raise UnknownProvider(
            f"{_role_var(role, 'BASE_URL')} is set but {_role_var(role, 'PROVIDER')} is "
            f"{provider!r}, which always calls the vendor's own endpoint and would "
            f"silently ignore it. Set {_role_var(role, 'PROVIDER')}={COMPATIBLE!r} to use "
            f"that endpoint, or unset {_role_var(role, 'BASE_URL')}."
        )

    if provider == COMPATIBLE:
        if not base_url:
            raise UnknownProvider(
                f"{_role_var(role, 'PROVIDER')} is {COMPATIBLE!r} but "
                f"{_role_var(role, 'BASE_URL')} is not set, so there is no endpoint to call"
            )
        # The verifier gets the KEY_1..KEY_6 rotation pool when one was
        # collected (Settings._verifier_api_keys already folds
        # VVRAG_VERIFIER_API_KEY into it as the first entry); every other
        # role/provider combination keeps the single-key path unchanged.
        if role == "verifier" and settings.verifier_api_keys:
            return LangChainChat(
                provider,
                model,
                base_url=base_url,
                api_keys=list(settings.verifier_api_keys),
                key_cooldown_s=settings.verifier_key_cooldown_s,
            )

        key_var = _role_var(role, "API_KEY")
        api_key = os.getenv(key_var)
        if not api_key:
            raise MissingApiKey(
                f"{key_var} is not set, which the {role} needs to reach {endpoint_label(base_url)}"
            )
        return LangChainChat(provider, model, base_url=base_url, api_key=api_key)

    key_var = _KEY_VAR[provider]
    if not os.getenv(key_var):
        raise MissingApiKey(f"{key_var} is not set, which the {role} needs to reach {provider}")
    return LangChainChat(provider, model)
