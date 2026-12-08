"""The seam that keeps LangChain out of every module except models.py."""

from pathlib import Path

import pytest

from visual_verify.agent.schemas import ClaimList, Verdict
from visual_verify.agent.types import FakeChat


def test_fake_chat_returns_the_scripted_response():
    chat = FakeChat("fake-reader", [ClaimList(claims=["a", "b"])])
    out = chat.structured("prompt", [], ClaimList)
    assert [c.text for c in out.claims] == ["a", "b"]


def test_fake_chat_returns_scripted_responses_in_order():
    chat = FakeChat(
        "fake",
        [
            Verdict(label="supported", confidence=0.9, reason="r1"),
            Verdict(label="unsupported", confidence=0.8, reason="r2"),
        ],
    )
    assert chat.structured("p", [], Verdict).label == "supported"
    assert chat.structured("p", [], Verdict).label == "unsupported"


def test_fake_chat_raises_when_the_script_runs_out():
    """Silently repeating the last response would make a test that calls the
    model more times than expected still pass."""
    chat = FakeChat("fake", [ClaimList(claims=["a"])])
    chat.structured("p", [], ClaimList)
    with pytest.raises(AssertionError, match="script exhausted"):
        chat.structured("p", [], ClaimList)


def test_fake_chat_records_what_it_was_asked():
    """Lets a test assert the claim and the regions actually reached the model,
    rather than only that a call happened."""
    chat = FakeChat("fake", [ClaimList(claims=["a"])])
    chat.structured("the prompt text", [], ClaimList)
    assert chat.calls[0].prompt == "the prompt text"


def test_fake_chat_records_every_image_it_was_given(tmp_path):
    """One call now carries several pages, so a test asserting only that AN
    image arrived would pass while the seam dropped all but the first."""
    chat = FakeChat("m", [ClaimList(claims=["a"])])
    chat.structured("p", [tmp_path / "one.png", tmp_path / "two.png"], ClaimList)

    assert chat.calls[0].image_paths == [tmp_path / "one.png", tmp_path / "two.png"]


def test_fake_chat_copies_image_paths_so_a_later_mutation_cannot_rewrite_the_record():
    """The next task builds one `pages` list and hands it to the reader, then
    the verifier. If `structured` stored the reference instead of a copy,
    mutating the caller's list after the call would silently rewrite what the
    recorded call shows, even though the model was actually sent the old
    contents."""
    chat = FakeChat("m", [ClaimList(claims=["a"]), ClaimList(claims=["b"])])
    pages = [Path("one.png"), Path("two.png")]

    chat.structured("p", pages, ClaimList)
    pages.append(Path("three.png"))
    chat.structured("p", pages, ClaimList)

    assert chat.calls[0].image_paths == [Path("one.png"), Path("two.png")]
    assert chat.calls[1].image_paths == [Path("one.png"), Path("two.png"), Path("three.png")]


def test_fake_chat_reports_a_model_id():
    """The cache keys on it, and the different-models test asserts on it."""
    assert FakeChat("fake-verifier", []).model_id == "fake-verifier"


def test_structured_is_safe_under_concurrent_calls():
    """FakeChat is shared across worker threads once verification runs
    concurrently (agent/core.py's ThreadPoolExecutor). Before a lock, two
    threads racing on self._next could read the same index -- one response
    gets returned twice, another is skipped, or an unrelated
    IndexError/AssertionError fires that has nothing to do with the actual
    scenario a test is scripting."""
    from concurrent.futures import ThreadPoolExecutor

    from pydantic import BaseModel

    class Dummy(BaseModel):
        n: int

    n = 20
    chat = FakeChat("m", [Dummy(n=i) for i in range(n)])

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: chat.structured("p", [], Dummy), range(n)))

    assert len(chat.calls) == n
    assert sorted(r.n for r in results) == list(range(n)), (
        "every scripted response must be consumed exactly once, none "
        "skipped or returned twice"
    )
