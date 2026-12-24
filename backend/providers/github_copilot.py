"""GitHub Copilot OAuth provider."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

import httpx

from .errors import describe_exception

from ..credentials import get_oauth_credential, set_oauth_credential
from ..oauth.github_copilot import fetch_copilot_account
from ..oauth.refresh import get_valid_access_token
from .base import LLMProvider
from .temperature import add_temperature_if_supported

logger = logging.getLogger(__name__)

COPILOT_BASE = "https://api.githubcopilot.com"
EDITOR_VERSION = "vscode/1.85.1"

COPILOT_MODEL_SEEDS = [
    {"id": "gpt-4.1", "name": "GPT-4.1", "is_free": True},
    {"id": "gpt-4o", "name": "GPT-4o", "is_free": True},
]

# Strict Free/Student allowlist for chat/completions (catalog often over-lists).
_COPILOT_FREE_ALLOWLIST = frozenset(
    {
        "gpt-4.1",
        "gpt-4o",
        "gpt-4o-mini",
        "raptor-mini",
        "goldeneye",
    }
)

# Included / 0× labels when API omits billing.multiplier (paid + free).
_COPILOT_KNOWN_FREE_IDS = frozenset(_COPILOT_FREE_ALLOWLIST)

# Catalog often marks these Free-capable; chat/completions rejects on Free.
_COPILOT_FREE_CHAT_BLOCKLIST = frozenset(
    {
        "gpt-5-mini",
    }
)


# Endpoint each model must be called through, learned from the live catalog.
_TRANSPORT_CHAT = "chat"
_TRANSPORT_RESPONSES = "responses"
_MODEL_TRANSPORT: Dict[str, str] = {}
_catalog_lock = asyncio.Lock()

# Models whose default reasoning effort is too slow for a council round. On a
# 20k-token review, grok-4.7 gave no answer within 400s at its default or at
# "medium", but finished in about 130s at "low". Others keep their own default.
_REASONING_EFFORT = {"grok-4.7": "low"}


def _copilot_transport(entry: Dict[str, Any]) -> Optional[str]:
    """Return the endpoint to call the model through, or None if not a text model.

    chat/completions wins when both are offered; newer GPT, Grok, and MAI models
    are only served through the Responses API.
    """
    mid = str(entry.get("id") or "").lower()
    # *-auto / *-free-auto are Copilot Auto router aliases — not callable model IDs.
    if mid.endswith("-auto") or mid.endswith("-free-auto") or mid == "auto":
        return None
    if "embedding" in mid:
        return None

    caps = entry.get("capabilities")
    if isinstance(caps, dict):
        family = str(caps.get("family") or "").lower()
        if "embedding" in family:
            return None

    endpoints = entry.get("supported_endpoints")
    if isinstance(endpoints, list) and endpoints:
        normalized = {str(e).lower().rstrip("/") for e in endpoints}
        if any(e.endswith("chat/completions") for e in normalized):
            return _TRANSPORT_CHAT
        # Exact match: "ws:/responses" is the WebSocket variant.
        if normalized & {"/responses", "/v1/responses"}:
            return _TRANSPORT_RESPONSES
        return None
    return _TRANSPORT_CHAT


def _copilot_model_allowed(entry: Dict[str, Any], *, is_free_plan: bool) -> bool:
    """Return True if this account may manually select the model for chat."""
    if _copilot_transport(entry) is None:
        return False
    mid = str(entry.get("id") or "").lower()
    if is_free_plan and mid in _COPILOT_FREE_CHAT_BLOCKLIST:
        return False
    if entry.get("model_picker_enabled") is False:
        return False
    policy = entry.get("policy")
    if isinstance(policy, dict) and str(policy.get("state", "")).lower() == "disabled":
        return False
    if is_free_plan and mid not in _COPILOT_FREE_ALLOWLIST:
        return False
    return True


def _friendly_copilot_error(status_code: int, body: str) -> str:
    code = None
    message = None
    try:
        parsed = json.loads(body)
        err = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(err, dict):
            code = err.get("code")
            message = err.get("message")
    except Exception:
        pass
    if code == "model_not_supported" or (
        isinstance(message, str) and "not supported" in message.lower()
    ):
        return (
            "Copilot rejected this model "
            f"(HTTP {status_code}). Auto/router IDs (names ending in -auto) and "
            "premium models outside your plan cannot be called via the API — "
            "pick a concrete model such as gpt-4.1 or gpt-4o "
            "(labeled · Free when included). Premium models need Copilot Pro+."
        )
    return f"Copilot API error: {status_code} - {body}"


def _copilot_headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Editor-Version": EDITOR_VERSION,
    }


async def _fetch_copilot_catalog(token: str) -> Optional[List[Any]]:
    """Fetch the raw model catalog and remember which endpoint each model needs."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(
            f"{COPILOT_BASE}/models", headers=_copilot_headers(token)
        )
    if response.status_code != 200:
        return None
    data = response.json()
    rows = data.get("data") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return None
    for row in rows:
        if isinstance(row, dict) and row.get("id"):
            _MODEL_TRANSPORT[str(row["id"])] = _copilot_transport(row) or _TRANSPORT_CHAT
    return rows


async def _resolve_transport(model: str, token: str) -> str:
    """Look up a model's endpoint, loading the catalog if it is not known yet.

    Saved councils can be queried after a restart before any model list request.
    """
    if model not in _MODEL_TRANSPORT:
        async with _catalog_lock:
            if model not in _MODEL_TRANSPORT:
                try:
                    if await _fetch_copilot_catalog(token) is not None:
                        # Not in the catalog: don't refetch on every query.
                        _MODEL_TRANSPORT.setdefault(model, _TRANSPORT_CHAT)
                except Exception:
                    logger.exception("Failed to look up Copilot model endpoint")
    return _MODEL_TRANSPORT.get(model, _TRANSPORT_CHAT)


def _build_responses_payload(model: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
    """Convert chat messages to a Responses API request.

    Temperature is left out because reasoning models reject it.
    """
    instructions: List[str] = []
    items: List[Dict[str, str]] = []
    for msg in messages:
        role = msg.get("role") or "user"
        content = msg.get("content") or ""
        if role == "system":
            instructions.append(content)
        else:
            items.append(
                {"role": "assistant" if role == "assistant" else "user", "content": content}
            )
    payload: Dict[str, Any] = {"model": model, "input": items, "store": False}
    if instructions:
        payload["instructions"] = "\n\n".join(instructions)
    effort = _REASONING_EFFORT.get(model)
    if effort:
        payload["reasoning"] = {"effort": effort}
    return payload


def _responses_usage(usage: Any) -> Optional[Dict[str, Any]]:
    """Rename Responses usage fields to the chat/completions names costs.py reads."""
    if not isinstance(usage, dict):
        return None
    return {
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "prompt_tokens_details": usage.get("input_tokens_details") or {},
        "completion_tokens_details": usage.get("output_tokens_details") or {},
    }


def _parse_responses_result(data: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a Responses API body to the provider result shape."""
    parts: List[str] = []
    for item in data.get("output") or []:
        # Skip reasoning items so hidden thinking never reaches the answer.
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "output_text":
                parts.append(str(part.get("text") or ""))
            elif part.get("type") == "refusal":
                parts.append(str(part.get("refusal") or ""))
    content = "".join(parts)
    usage = _responses_usage(data.get("usage"))
    if data.get("status") == "failed" or not content:
        detail = (data.get("error") or {}).get("message") or (
            data.get("incomplete_details") or {}
        ).get("reason")
        return {
            "error": True,
            "error_message": "Copilot returned no answer" + (f": {detail}" if detail else ""),
            "usage": usage,
        }
    return {"content": content, "usage": usage, "error": False}


def _is_copilot_free_model(entry: Dict[str, Any]) -> bool:
    """True for included/0× models (safe for Free plan; no premium multiplier)."""
    mid = str(entry.get("id") or "").lower()
    if mid.endswith("-auto") or mid.endswith("-free-auto") or mid == "auto":
        return False
    if mid in _COPILOT_FREE_CHAT_BLOCKLIST:
        return False
    billing = entry.get("billing")
    if isinstance(billing, dict) and billing.get("multiplier") is not None:
        try:
            return float(billing["multiplier"]) == 0.0
        except (TypeError, ValueError):
            pass
    return mid in _COPILOT_KNOWN_FREE_IDS


def _copilot_display_name(mid: str, *, is_free: bool) -> str:
    base = f"{mid} [Copilot]"
    return f"{base} · Free" if is_free else base


def _normalize_copilot_models(
    rows: List[Any], *, is_free_plan: bool = False
) -> List[Dict[str, Any]]:
    models: List[Dict[str, Any]] = []
    for m in rows:
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        if not mid or not _copilot_model_allowed(m, is_free_plan=is_free_plan):
            continue
        is_free = _is_copilot_free_model(m) or is_free_plan
        models.append(
            {
                "id": f"github-copilot:{mid}",
                "name": _copilot_display_name(str(mid), is_free=is_free),
                "provider": "GitHub Copilot",
                "source": "github-copilot",
                "is_free": is_free,
            }
        )
    return models


def get_cached_copilot_account() -> Optional[Dict[str, Any]]:
    cred = get_oauth_credential("github-copilot")
    if not cred:
        return None
    data = cred.get("providerData")
    if not isinstance(data, dict):
        return None
    account = data.get("copilot")
    return account if isinstance(account, dict) else None


async def ensure_copilot_account() -> Optional[Dict[str, Any]]:
    """Return plan summary, refreshing from GitHub when missing."""
    cached = get_cached_copilot_account()
    if cached and "is_free_plan" in cached:
        return cached
    cred = get_oauth_credential("github-copilot")
    if not cred:
        return None
    ghu = cred.get("refresh") or ""
    if not ghu:
        return cached
    try:
        account = await fetch_copilot_account(ghu)
    except Exception:
        logger.exception("Failed to refresh Copilot account plan")
        return cached
    provider_data = dict(cred.get("providerData") or {})
    provider_data["copilot"] = account
    cred = dict(cred)
    cred["providerData"] = provider_data
    set_oauth_credential("github-copilot", cred)
    return account


class GitHubCopilotProvider(LLMProvider):
    async def query(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        timeout: float = 120.0,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        try:
            token = await get_valid_access_token("github-copilot")
        except Exception as exc:
            return {"error": True, "error_message": str(exc)}

        model = model_id.removeprefix("github-copilot:")
        try:
            use_responses = await _resolve_transport(model, token) == _TRANSPORT_RESPONSES
            if use_responses:
                path = "/responses"
                payload = _build_responses_payload(model, messages)
            else:
                path = "/chat/completions"
                payload = add_temperature_if_supported(
                    {"model": model, "messages": messages},
                    model,
                    "github-copilot",
                    temperature,
                )
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    f"{COPILOT_BASE}{path}",
                    headers=_copilot_headers(token),
                    json=payload,
                )
                if response.status_code != 200:
                    return {
                        "error": True,
                        "error_message": _friendly_copilot_error(
                            response.status_code, response.text
                        ),
                    }
                data = response.json()
                if use_responses:
                    return _parse_responses_result(data)
                content = data["choices"][0]["message"]["content"]
                return {"content": content, "usage": data.get("usage"), "error": False}
        except Exception as e:
            return {"error": True, "error_message": describe_exception(e, timeout)}

    async def get_models(self) -> List[Dict[str, Any]]:
        if not get_oauth_credential("github-copilot"):
            return []
        account = await ensure_copilot_account()
        is_free_plan = bool(account and account.get("is_free_plan"))
        try:
            token = await get_valid_access_token("github-copilot")
            rows = await _fetch_copilot_catalog(token)
            if rows:
                models = _normalize_copilot_models(rows, is_free_plan=is_free_plan)
                if models:
                    return models
        except Exception:
            logger.exception("Failed to list Copilot models")
        # Free fallback seeds; paid keeps seeds too if catalog empty.
        return [
            {
                "id": f"github-copilot:{s['id']}",
                "name": _copilot_display_name(s["id"], is_free=True),
                "provider": "GitHub Copilot",
                "source": "github-copilot",
                "is_free": True,
            }
            for s in COPILOT_MODEL_SEEDS
        ]

    async def validate_key(self, api_key: str) -> Dict[str, Any]:
        if get_oauth_credential("github-copilot"):
            account = await ensure_copilot_account()
            plan = (account or {}).get("copilot_plan") or "connected"
            sku = (account or {}).get("access_type_sku")
            tier = "Free" if (account or {}).get("is_free_plan") else "Paid"
            detail = f"{tier}"
            if plan:
                detail += f" ({plan})"
            if sku:
                detail += f" · {sku}"
            return {"success": True, "message": f"GitHub Copilot OAuth connected — {detail}"}
        return {"success": False, "message": "GitHub Copilot OAuth not connected"}
