"""GitHub Copilot model filtering, plan classification, and error mapping."""

import json

import httpx
import pytest
import respx

from backend.costs import normalize_usage
from backend.oauth.github_copilot import classify_copilot_account
from backend.providers import github_copilot
from backend.providers.github_copilot import (
    COPILOT_BASE,
    GitHubCopilotProvider,
    _copilot_model_allowed,
    _friendly_copilot_error,
    _is_copilot_free_model,
    _normalize_copilot_models,
)


def test_classify_free_sku():
    account = classify_copilot_account(
        {"login": "alice", "access_type_sku": "free_limited_copilot", "copilot_plan": "individual"}
    )
    assert account["is_free_plan"] is True
    assert account["login"] == "alice"


def test_classify_student_sku():
    account = classify_copilot_account(
        {"access_type_sku": "free_educational_quota", "copilot_plan": "individual"}
    )
    assert account["is_free_plan"] is True


def test_classify_paid_plan():
    account = classify_copilot_account(
        {"access_type_sku": "copilot_individual_pro", "copilot_plan": "individual_pro"}
    )
    assert account["is_free_plan"] is False


def test_free_plan_allowlist_hides_premium_and_gpt5_mini():
    rows = [
        {"id": "gpt-4.1", "model_picker_enabled": True},
        {"id": "gpt-4o", "model_picker_enabled": True},
        {"id": "gpt-5-mini", "model_picker_enabled": True, "billing": {"multiplier": 0}},
        {"id": "gemini-3.5-flash", "model_picker_enabled": True},
        {"id": "gpt-5.4", "model_picker_enabled": True},
    ]
    free_ids = {m["id"] for m in _normalize_copilot_models(rows, is_free_plan=True)}
    paid_ids = {m["id"] for m in _normalize_copilot_models(rows, is_free_plan=False)}
    assert free_ids == {"github-copilot:gpt-4.1", "github-copilot:gpt-4o"}
    assert "github-copilot:gpt-5.4" in paid_ids
    assert "github-copilot:gemini-3.5-flash" in paid_ids
    assert "github-copilot:gpt-5-mini" not in free_ids


def test_copilot_excludes_auto_router_aliases():
    rows = [
        {"id": "gpt-5.6-luna-free-auto", "model_picker_enabled": True},
        {"id": "goldeneye-free-auto", "model_picker_enabled": True},
        {"id": "gpt-4.1", "model_picker_enabled": True},
        {"id": "text-embedding-3-small", "model_picker_enabled": True},
    ]
    models = _normalize_copilot_models(rows, is_free_plan=True)
    ids = {m["id"] for m in models}
    assert ids == {"github-copilot:gpt-4.1"}


def test_copilot_requires_a_supported_text_endpoint_when_listed():
    rows = [
        {
            "id": "responses-only",
            "model_picker_enabled": True,
            "supported_endpoints": ["/responses", "ws:/responses"],
        },
        {
            "id": "websocket-only",
            "model_picker_enabled": True,
            "supported_endpoints": ["ws:/responses"],
        },
        {
            "id": "image-model",
            "model_picker_enabled": True,
            "supported_endpoints": ["/v1/images/generations"],
        },
        {
            "id": "disabled-responses",
            "model_picker_enabled": True,
            "policy": {"state": "disabled"},
            "supported_endpoints": ["/responses"],
        },
        {
            "id": "gpt-4o",
            "model_picker_enabled": True,
            "supported_endpoints": ["/chat/completions"],
        },
    ]
    models = _normalize_copilot_models(rows, is_free_plan=False)
    ids = {m["id"] for m in models}
    assert ids == {"github-copilot:responses-only", "github-copilot:gpt-4o"}


def test_copilot_free_label_on_included_models():
    rows = [
        {"id": "gpt-4.1", "billing": {"multiplier": 0}},
        {"id": "gemini-3.5-flash", "billing": {"multiplier": 14}, "model_picker_enabled": True},
        {"id": "gpt-4o"},
    ]
    by_id = {m["id"]: m for m in _normalize_copilot_models(rows, is_free_plan=False)}
    assert by_id["github-copilot:gpt-4.1"]["is_free"] is True
    assert "· Free" in by_id["github-copilot:gpt-4.1"]["name"]
    assert by_id["github-copilot:gpt-4o"]["is_free"] is True
    assert by_id["github-copilot:gemini-3.5-flash"]["is_free"] is False


def test_is_copilot_free_model_multiplier():
    assert _is_copilot_free_model({"id": "x", "billing": {"multiplier": 0}}) is True
    assert _is_copilot_free_model({"id": "x", "billing": {"multiplier": 0.33}}) is False
    assert _is_copilot_free_model({"id": "gpt-5.6-luna-free-auto"}) is False


def test_copilot_model_allowed_defaults():
    assert _copilot_model_allowed({"id": "gpt-4o"}, is_free_plan=True) is True
    assert _copilot_model_allowed({"id": "gpt-5-mini"}, is_free_plan=True) is False
    assert _copilot_model_allowed({"id": "gpt-5.4"}, is_free_plan=False) is True


def test_friendly_model_not_supported_message():
    body = (
        '{"error":{"message":"The requested model is not supported.",'
        '"code":"model_not_supported"}}'
    )
    msg = _friendly_copilot_error(400, body)
    assert "Auto/router" in msg
    assert "gpt-4.1" in msg


CATALOG = {
    "data": [
        {"id": "gpt-new", "supported_endpoints": ["/responses", "ws:/responses"]},
        {"id": "claude-x", "supported_endpoints": ["/v1/messages", "/chat/completions"]},
        {"id": "both", "supported_endpoints": ["/responses", "/chat/completions"]},
    ]
}
MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello"},
    {"role": "user", "content": "Again"},
]


@pytest.fixture
def copilot_api(monkeypatch):
    async def fake_token(_provider):
        return "test-token"

    monkeypatch.setattr(github_copilot, "get_valid_access_token", fake_token)
    monkeypatch.setattr(github_copilot, "_MODEL_TRANSPORT", {})
    with respx.mock(base_url=COPILOT_BASE, assert_all_called=False) as router:
        router.get("/models").mock(return_value=httpx.Response(200, json=CATALOG))
        router.post("/chat/completions").mock(
            return_value=httpx.Response(
                200, json={"choices": [{"message": {"content": "chat answer"}}]}
            )
        )
        yield router


def _mock_responses(router, body, status=200):
    return router.post("/responses").mock(return_value=httpx.Response(status, json=body))


async def test_responses_only_model_uses_responses_endpoint(copilot_api):
    route = _mock_responses(
        copilot_api,
        {
            "status": "completed",
            "output": [
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "secret"}]},
                {"type": "message", "content": [{"type": "output_text", "text": "answer"}]},
            ],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 7,
                "total_tokens": 17,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens_details": {"reasoning_tokens": 5},
            },
        },
    )
    result = await GitHubCopilotProvider().query("github-copilot:gpt-new", MESSAGES)

    assert result["error"] is False
    assert result["content"] == "answer"
    assert json.loads(route.calls.last.request.content) == {
        "model": "gpt-new",
        "instructions": "Be brief.",
        "input": MESSAGES[1:],
        "store": False,
    }
    usage = normalize_usage(result["usage"])
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (10, 7, 17)
    assert usage["cached_input_tokens"] == 4
    assert usage["reasoning_tokens"] == 5


@pytest.mark.parametrize("model", ["claude-x", "both", "not-in-catalog"])
async def test_other_models_keep_using_chat_completions(copilot_api, model):
    responses = _mock_responses(copilot_api, {})
    provider = GitHubCopilotProvider()
    for _ in range(2):
        result = await provider.query(f"github-copilot:{model}", MESSAGES, temperature=0.3)
        assert result["content"] == "chat answer"
    assert not responses.called
    sent = json.loads(copilot_api.routes[1].calls.last.request.content)
    assert sent == {"model": model, "messages": MESSAGES, "temperature": 0.3}
    # The catalog is looked up once, not on every query.
    assert copilot_api.routes[0].call_count == 1


async def test_catalog_failure_falls_back_to_chat(copilot_api):
    copilot_api.get("/models").mock(return_value=httpx.Response(500))
    result = await GitHubCopilotProvider().query("github-copilot:claude-x", MESSAGES)
    assert result["content"] == "chat answer"


@pytest.mark.parametrize(
    "body, detail",
    [
        ({"status": "failed", "error": {"message": "boom"}, "output": []}, "boom"),
        (
            {
                "status": "incomplete",
                "error": None,
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
            "max_output_tokens",
        ),
    ],
)
async def test_responses_without_answer_is_an_error(copilot_api, body, detail):
    _mock_responses(copilot_api, body)
    result = await GitHubCopilotProvider().query("github-copilot:gpt-new", MESSAGES)
    assert result["error"] is True
    assert detail in result["error_message"]


async def test_responses_http_error_is_reported(copilot_api):
    _mock_responses(copilot_api, {"error": {"message": "nope"}}, status=429)
    result = await GitHubCopilotProvider().query("github-copilot:gpt-new", MESSAGES)
    assert result["error"] is True
    assert "429" in result["error_message"]


def test_only_slow_reasoning_models_get_an_effort_override():
    grok = github_copilot._build_responses_payload("grok-4.7", MESSAGES)
    other = github_copilot._build_responses_payload("gpt-new", MESSAGES)
    assert grok["reasoning"] == {"effort": "low"}
    assert "reasoning" not in other
