"""Validated, environment-driven configuration.

Every tunable (model parameters, execution limits, budgets, access rules) lives here so
behaviour is changed by configuration, not code. Values are read from the environment
or a local `.env` file; see `.env.example` for the full list.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _split_csv(value: object) -> object:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return value


CsvList = Annotated[list[str], NoDecode]


#: The gateway's built-in default for `assistant.gateway.key`. Acceptable on a laptop only.
LOCAL_GATEWAY_KEY = "local-development-only"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Service ──────────────────────────────────────────────────────────────
    app_env: str = "local"
    host: str = "127.0.0.1"
    port: int = Field(default=8200, ge=1, le=65535)
    log_level: str = "INFO"
    #: "text" for people, "json" for a log pipeline.
    log_format: Literal["text", "json"] = "text"
    #: Origin of the web interface (a separate application). The gateway forwards the
    #: browser's Origin header; state-changing requests from any other origin are
    #: refused (CSRF defence in depth on top of the session token).
    public_origin: str = "http://localhost:5180"
    #: Additional interface origins allowed outside production.
    dev_origins: CsvList = []
    #: Host names this service answers to, in addition to those of the origins above.
    #: Requests for any other Host are refused (DNS-rebinding defence).
    allowed_hosts: CsvList = ["localhost", "127.0.0.1"]
    #: Largest request body accepted on any endpoint.
    max_request_body_bytes: int = Field(default=65_536, ge=4096, le=1_048_576)
    #: Platform permission slugs that may read usage metrics and traces.
    admin_permissions: CsvList = ["super-admin"]
    database_path: Path = PROJECT_ROOT / "data" / "assistant.db"

    # ── Platform (API gateway) ───────────────────────────────────────────
    gateway_url: str = "http://127.0.0.1:8080"
    gateway_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    gateway_connect_timeout_seconds: float = Field(default=5.0, gt=0, le=30)
    gateway_max_retries: int = Field(default=2, ge=0, le=5)
    #: Hard cap on a single platform response body, to protect memory.
    gateway_max_response_bytes: int = Field(default=8_000_000, ge=100_000)
    #: Secret the gateway adds to every request it routes here (`assistant.gateway.key`
    #: in the gateway). When set, assistant endpoints refuse a request without it, so
    #: every chat request has passed the gateway's session, idle-timeout and throttle
    #: checks. Empty disables the check (tests and stand-alone development only).
    gateway_shared_key: str = ""

    # ── Running as a platform microservice ────────────────────────────────────────
    #: Register with the platform discovery server so the gateway routes here by name
    #: (`lb://assistant-service`). Off: the gateway needs this service's fixed address.
    eureka_enabled: bool = False
    #: The discovery server's address, with its credentials if it requires them
    #: (the same value the Java services use in eureka.client.serviceUrl.defaultZone).
    eureka_url: str = "http://localhost:8761/eureka"
    eureka_app_name: str = Field(default="assistant-service", pattern=r"^[A-Za-z0-9-]{1,60}$")
    #: The address the gateway should use to reach this service.
    eureka_instance_host: str = "127.0.0.1"
    eureka_heartbeat_seconds: int = Field(default=10, ge=2, le=60)
    session_cookie_names: CsvList = ["__Host-PLATFORMSESSION", "PLATFORMSESSION"]
    #: How long a verified identity is reused before re-checking with the gateway.
    identity_cache_seconds: float = Field(default=15.0, ge=0, le=120)

    # ── LLM provider ─────────────────────────────────────────────────────────
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    #: Model for the specialist agents and the synthesizer.
    openai_model: str = "gpt-4o"
    #: Cheaper model for the routing decision.
    openai_router_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    #: Optional seed for more repeatable outputs (best effort on the provider side).
    llm_seed: int | None = None
    #: Some reasoning models reject sampling parameters; set false to omit them.
    llm_send_sampling_params: bool = True

    #: Screen each prompt with the provider's moderation endpoint (fails open).
    moderation_enabled: bool = True
    moderation_model: str = "omni-moderation-latest"
    moderation_timeout_seconds: float = Field(default=4.0, gt=0, le=30)

    # ── Guardrails ───────────────────────────────────────────────────────────
    #: "mask" hides e-mail addresses and phone fields in platform data shown to the model.
    pii_redaction: Literal["mask", "off"] = "mask"
    #: Match every material figure in an answer against the platform data read for it.
    grounding_check: bool = True

    # ── Caching (in process; 0 disables a cache) ─────────────────────────────
    router_cache_seconds: float = Field(default=3600.0, ge=0, le=86_400)
    #: Per-user reuse of an identical platform read. Keep short: answers must stay current.
    tool_cache_seconds: float = Field(default=30.0, ge=0, le=600)
    cache_max_entries: int = Field(default=2000, ge=10, le=100_000)

    # ── Observability ────────────────────────────────────────────────────────
    trace_retention_days: int = Field(default=30, ge=1, le=3650)

    # ── Generation defaults and the bounds a user may choose within ──────────
    default_temperature: float = Field(default=0.1, ge=0, le=2)
    max_temperature: float = Field(default=1.0, ge=0, le=2)
    default_top_p: float = Field(default=1.0, gt=0, le=1)
    default_max_output_tokens: int = Field(default=1200, ge=64)
    min_max_output_tokens: int = Field(default=256, ge=64)
    max_max_output_tokens: int = Field(default=4000, ge=64)
    #: Routing is a classification: always deterministic and short.
    router_temperature: float = Field(default=0.0, ge=0, le=2)
    router_max_output_tokens: int = Field(default=200, ge=32)

    # ── Per-turn execution limits ────────────────────────────────────────────
    max_prompt_chars: int = Field(default=4000, ge=100)
    #: Prior messages (user + assistant) replayed to the model.
    max_history_messages: int = Field(default=12, ge=0, le=100)
    max_history_chars: int = Field(default=12_000, ge=0)
    #: Model ⇄ tool round trips an agent may take before it must answer.
    max_agent_iterations: int = Field(default=6, ge=1, le=20)
    max_tool_calls_per_turn: int = Field(default=16, ge=1, le=100)
    #: Characters of a single tool result passed back to the model.
    max_tool_result_chars: int = Field(default=14_000, ge=1000)
    #: Rows kept from any list in a tool result (the true count is always reported).
    max_tool_list_items: int = Field(default=40, ge=5, le=500)
    turn_timeout_seconds: float = Field(default=180.0, gt=0, le=900)

    # ── Per-user limits and budgets ──────────────────────────────────────────
    rate_limit_per_minute: int = Field(default=12, ge=1)
    rate_limit_per_day: int = Field(default=300, ge=1)
    max_concurrent_turns_per_user: int = Field(default=2, ge=1)
    #: Total tokens (input + output) a user may consume per UTC day. 0 disables.
    daily_token_budget_per_user: int = Field(default=600_000, ge=0)
    max_conversations_per_user: int = Field(default=200, ge=1)
    conversation_retention_days: int = Field(default=90, ge=1)

    # ── Knowledge sync (cross-project index, refreshed by scheduled polling) ──
    kb_enabled: bool = False
    #: Platform machine client used by the indexer (registered by a super-admin).
    platform_client_id: str | None = None
    platform_client_secret: SecretStr | None = None
    kb_sync_interval_seconds: float = Field(default=3600.0, ge=30, le=86_400)
    #: Projects re-read from the platform in one cycle: bounds the load placed on the platform.
    kb_max_projects_per_cycle: int = Field(default=100, ge=1, le=500)
    #: Pause between platform calls made by the indexer.
    kb_request_delay_ms: int = Field(default=150, ge=0, le=10_000)
    #: Projects in an active stage are refreshed at least this often.
    kb_active_refresh_minutes: float = Field(default=180.0, ge=1)
    #: All other projects are refreshed at least this often.
    kb_idle_refresh_hours: float = Field(default=24.0, ge=0.1)
    kb_active_stages: CsvList = ["ESTIMATION", "BOQ", "PACKAGE", "PR"]
    kb_max_projects: int = Field(default=5000, ge=10)
    kb_max_packages_per_project: int = Field(default=300, ge=10)
    #: Semantic (meaning-based) search. Off by default: enabling it sends the text of
    #: every indexed platform record to the embedding provider.
    kb_semantic_enabled: bool = False
    openai_embedding_model: str = "text-embedding-3-small"
    kb_embedding_dimensions: int = Field(default=256, ge=64, le=3072)
    kb_embed_max_docs_per_cycle: int = Field(default=2000, ge=1, le=100_000)
    #: Cosine similarity below which a semantic match is ignored.
    kb_semantic_min_similarity: float = Field(default=0.25, ge=0, le=1)

    # ── Access: permission slugs (any one grants the agent) ──────────────────
    qs_agent_permissions: CsvList = [
        "super-admin", "qs-head", "qs-manager", "business-head", "city-business-head",
        "finance-head", "ceo", "md", "view-projects", "edit-projects",
        "edit-estimation", "approve-estimation",
    ]
    procurement_agent_permissions: CsvList = [
        "super-admin", "procurement-head", "procurement-manager", "business-head",
        "city-business-head", "finance-head", "ceo", "md", "view-package",
        "edit-package", "view-event", "edit-event",
    ]

    @field_validator(
        "dev_origins", "session_cookie_names", "qs_agent_permissions", "kb_active_stages",
        "procurement_agent_permissions", "allowed_hosts", "admin_permissions", mode="before",
    )
    @classmethod
    def _csv(cls, value: object) -> object:
        return _split_csv(value)

    @field_validator("gateway_url", "public_origin")
    @classmethod
    def _no_trailing_slash(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("must be an http(s) URL")
        return value

    @model_validator(mode="after")
    def _coherent_bounds(self) -> "Settings":
        if self.default_temperature > self.max_temperature:
            raise ValueError("DEFAULT_TEMPERATURE must not exceed MAX_TEMPERATURE")
        if not (self.min_max_output_tokens <= self.default_max_output_tokens
                <= self.max_max_output_tokens):
            raise ValueError("output token default must lie within its min/max bounds")
        if self.is_production:
            if not self.public_origin.startswith("https://"):
                raise ValueError("PUBLIC_ORIGIN must be https when APP_ENV is production")
            if any(not origin.startswith("https://") for origin in self.dev_origins):
                raise ValueError("DEV_ORIGINS must be empty or https when APP_ENV is production")
            if len(self.gateway_shared_key) < 24 or self.gateway_shared_key == LOCAL_GATEWAY_KEY:
                raise ValueError("GATEWAY_SHARED_KEY must be a private value of at least 24 characters "
                                 "when APP_ENV is production")
        return self

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() in {"production", "prod"}

    @property
    def semantic_configured(self) -> bool:
        return bool(self.kb_semantic_enabled and self.llm_configured)

    @property
    def trusted_hosts(self) -> list[str]:
        from urllib.parse import urlsplit

        hosts = {urlsplit(origin).hostname or "" for origin in self.allowed_origins}
        hosts.update(h.strip().lower() for h in self.allowed_hosts)
        return sorted(h for h in hosts if h)

    def security_warnings(self) -> list[str]:
        """Settings that are acceptable locally but should be reviewed before go-live."""
        warnings: list[str] = []
        from urllib.parse import urlsplit

        local = (urlsplit(self.public_origin).hostname or "") in {"localhost", "127.0.0.1", "::1"}
        if not self.public_origin.startswith("https://") and not local:
            warnings.append("PUBLIC_ORIGIN is not https: the session cookie travels unencrypted")
        if self.host in {"0.0.0.0", "::"} and not self.is_production:
            warnings.append("HOST binds every interface while APP_ENV is not production")
        if self.dev_origins and self.is_production:
            warnings.append("DEV_ORIGINS is set in production")
        if not self.gateway_shared_key:
            warnings.append("GATEWAY_SHARED_KEY is not set: assistant endpoints can be called "
                            "without passing through the platform gateway")
        if self.pii_redaction == "off":
            warnings.append("PII_REDACTION is off: e-mail addresses and phone fields reach the model")
        if not self.grounding_check:
            warnings.append("GROUNDING_CHECK is off: figures in answers are not verified")
        return warnings

    @property
    def llm_configured(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())

    @property
    def kb_configured(self) -> bool:
        return bool(self.kb_enabled and self.platform_client_id and self.platform_client_secret
                    and self.platform_client_secret.get_secret_value().strip())

    @property
    def allowed_origins(self) -> frozenset[str]:
        return frozenset([self.public_origin, *(o.rstrip("/") for o in self.dev_origins)])


@lru_cache
def get_settings() -> Settings:
    return Settings()
