from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
from pydantic import ValidationError
import pytest

from tests.conftest import build_test_vibe_config
from tests.stubs.fake_config_orchestrator import FakeConfigOrchestrator
from vibe.app_server._account import (
    AccountGatewayUnauthorized,
    AccountGatewayUnavailable,
    HttpAccountGateway,
    WhoAmIResult,
    _key_preview,
    reconcile_tenant_domains,
)
from vibe.app_server.models import AccountPlanKind, AccountView
from vibe.app_server.protocol import AccountReadParams
from vibe.core.config import DEFAULT_MISTRAL_API_ENV_KEY, ProviderConfig
from vibe.core.platform_auth import ApiKeyPlatformCredentialProvider
from vibe.setup.auth import AuthState, AuthStateKind


@pytest.mark.asyncio
async def test_http_account_gateway_parses_strict_response(respx_mock) -> None:
    route = respx_mock.get("https://console.test/api/vibe/whoami").mock(
        return_value=httpx.Response(
            200,
            json={
                "plan_type": "CHAT",
                "plan_name": "INDIVIDUAL",
                "prompt_switching_to_pro_plan": False,
            },
        )
    )

    result = await HttpAccountGateway().read(
        base_url="https://console.test",
        credentials=ApiKeyPlatformCredentialProvider.from_api_key("server-secret"),
    )

    assert result == WhoAmIResult(
        plan_type=AccountPlanKind.CHAT,
        plan_name="INDIVIDUAL",
        prompt_switching_to_pro_plan=False,
    )
    assert route.calls.last.request.headers["Authorization"] == "Bearer server-secret"


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 403])
async def test_http_account_gateway_maps_unauthorized_status(
    respx_mock, status_code: int
) -> None:
    respx_mock.get("https://console.test/api/vibe/whoami").mock(
        return_value=httpx.Response(status_code)
    )

    with pytest.raises(AccountGatewayUnauthorized):
        await HttpAccountGateway().read(
            base_url="https://console.test",
            credentials=ApiKeyPlatformCredentialProvider.from_api_key("server-secret"),
        )


@pytest.mark.asyncio
async def test_http_account_gateway_maps_server_error_to_unavailable(
    respx_mock,
) -> None:
    respx_mock.get("https://console.test/api/vibe/whoami").mock(
        return_value=httpx.Response(500)
    )

    with pytest.raises(AccountGatewayUnavailable):
        await HttpAccountGateway().read(
            base_url="https://console.test",
            credentials=ApiKeyPlatformCredentialProvider.from_api_key("server-secret"),
        )


@pytest.mark.asyncio
async def test_http_account_gateway_ignores_extra_response_fields(respx_mock) -> None:
    respx_mock.get("https://console.test/api/vibe/whoami").mock(
        return_value=httpx.Response(
            200, json={"plan_type": "CHAT", "plan_name": "FREE", "legacy": True}
        )
    )

    result = await HttpAccountGateway().read(
        base_url="https://console.test",
        credentials=ApiKeyPlatformCredentialProvider.from_api_key("server-secret"),
    )

    assert result == WhoAmIResult(plan_type=AccountPlanKind.CHAT, plan_name="FREE")


@pytest.mark.asyncio
async def test_http_account_gateway_rejects_unknown_plan_type(respx_mock) -> None:
    respx_mock.get("https://console.test/api/vibe/whoami").mock(
        return_value=httpx.Response(
            200, json={"plan_type": "NEW_PLAN", "plan_name": "future"}
        )
    )

    with pytest.raises(AccountGatewayUnavailable):
        await HttpAccountGateway().read(
            base_url="https://console.test",
            credentials=ApiKeyPlatformCredentialProvider.from_api_key("server-secret"),
        )


def test_account_wire_models_reject_extra_fields() -> None:
    with pytest.raises(ValidationError):
        AccountView.model_validate({"status": "ready", "legacy": True})
    with pytest.raises(ValidationError):
        AccountReadParams.model_validate({
            "sessionId": "session",
            "apiKey": "client-secret",
        })


class _ReconcileSpies:
    """Records what reconcile_tenant_domains asks the persistence layer to do."""

    def __init__(self) -> None:
        self.provider_calls: list[str] = []  # captured api_base per call
        self.vibe_calls: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from vibe.app_server import _account as account_module

        async def _fake_apply_provider_to_config(
            _orchestrator, provider, *, reason: str
        ) -> bool:
            self.provider_calls.append(provider.api_base)
            return True

        async def _fake_apply_vibe_base_url(
            _orchestrator, vibe_base_url, *, reason: str
        ) -> bool:
            self.vibe_calls.append(vibe_base_url)
            return True

        monkeypatch.setattr(
            account_module, "apply_provider_to_config", _fake_apply_provider_to_config
        )
        monkeypatch.setattr(
            account_module, "apply_vibe_base_url", _fake_apply_vibe_base_url
        )


@pytest.mark.asyncio
async def test_reconcile_tenant_domains_preserves_api_base_when_opted_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preserve_api_base flag skips the api_base heal but not the chat heal."""
    spies = _ReconcileSpies()
    spies.install(monkeypatch)

    from vibe.core.config import DEFAULT_PROVIDERS

    provider = DEFAULT_PROVIDERS[0].model_copy(
        update={"api_base": "https://connector.acme:443/v1", "preserve_api_base": True}
    )
    config = build_test_vibe_config(providers=[provider])
    await reconcile_tenant_domains(
        FakeConfigOrchestrator(config),
        WhoAmIResult(
            plan_type=AccountPlanKind.API,
            plan_name="FREE",
            api_base="https://api.tenant.acme",
            vibe_base="https://chat.tenant.acme",
        ),
        provider_name=config.get_active_provider().name,
    )

    assert spies.provider_calls == []  # api heal opted out
    assert spies.vibe_calls == ["https://chat.tenant.acme"]  # chat still healed


def test_key_preview_masks_all_but_the_last_four_chars() -> None:
    assert _key_preview("mstrl_0123456789abcdef") == "****cdef"
    assert (
        _key_preview("123456789abcdef0") == "****def0"
    )  # 16 chars: suffix is exactly a quarter
    # Shorter than 4x the suffix length: showing it would exceed a quarter of the key.
    assert _key_preview("abcde") == "****"
    assert _key_preview("123456789abcdef") == "****"


def _sign_out_host() -> MagicMock:
    from vibe.core.types import Backend

    provider = ProviderConfig(
        name="mistral",
        api_base="https://api.mistral.ai/v1",
        api_key_env_var=DEFAULT_MISTRAL_API_ENV_KEY,
        browser_auth_base_url="https://console.mistral.ai",
        browser_auth_api_base_url="https://console.mistral.ai/api",
        backend=Backend.MISTRAL,
    )
    return MagicMock(config=MagicMock(provider=provider))


def _auth_state(kind: AuthStateKind, *, sign_out_available: bool) -> AuthState:
    return AuthState(
        kind=kind,
        can_use_active_provider=True,
        sign_out_available=sign_out_available,
        env_key=DEFAULT_MISTRAL_API_ENV_KEY,
    )


@pytest.mark.asyncio
async def test_sign_out_refuses_when_credentials_are_not_vibe_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vibe.app_server._account import AccountController
    from vibe.app_server._dispatch import RequestFailure

    host = _sign_out_host()
    controller = AccountController(host)
    monkeypatch.setattr(
        "vibe.app_server._account.assess_auth_state",
        lambda provider: _auth_state(
            AuthStateKind.PROCESS_ENV, sign_out_available=False
        ),
    )
    removed = MagicMock()
    monkeypatch.setattr("vibe.app_server._account.remove_api_key", removed)

    with pytest.raises(RequestFailure):
        await controller.sign_out()

    removed.assert_not_called()


@pytest.mark.asyncio
async def test_sign_out_clears_every_vibe_owned_credential(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from vibe.app_server._account import AccountController

    host = _sign_out_host()
    controller = AccountController(host)
    monkeypatch.setattr(
        "vibe.app_server._account.assess_auth_state",
        lambda provider: _auth_state(AuthStateKind.OS_KEYRING, sign_out_available=True),
    )
    removed = MagicMock()
    cleared_mechanism = MagicMock()
    oidc_clear = AsyncMock()
    monkeypatch.setattr("vibe.app_server._account.remove_api_key", removed)
    monkeypatch.setattr(
        "vibe.app_server._account.clear_persisted_auth_mechanism", cleared_mechanism
    )
    monkeypatch.setattr(
        "vibe.app_server._account.OidcCredentialStore",
        MagicMock(return_value=MagicMock(clear=oidc_clear)),
    )
    cache_file = tmp_path / "whoami_cache.json"
    cache_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "vibe.app_server._account.WHOAMI_CACHE_FILE", MagicMock(path=cache_file)
    )

    await controller.sign_out()

    removed.assert_called_once_with(host.config.provider)
    cleared_mechanism.assert_called_once_with()
    oidc_clear.assert_awaited_once()
    assert not cache_file.exists()
