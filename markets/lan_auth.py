"""Home-network access to the markets data (2026-10-31).

The data is personal, so the API was served to this machine only. The user now opens the dashboard
from an iPad or phone on the home Wi-Fi: a request from a private (RFC 1918) address is let in when it
carries a valid sign-in token of the quant realm, the same Keycloak token quant_ui logs in with
(an Authorization: Bearer header, or the qt_token cookie quant_ui sets). The signature is checked
against the realm's public keys, expiry, optional issuer, and required realm role (`quant-read`).
Tailnet (100.64/10) and public addresses stay out; optional `LAN_ALLOWED_CIDRS` narrows access to
explicit home-subnet CIDRs. Off unless MARKETS_LAN_ACCESS=1 (run_host.sh).
"""

import ipaddress
import os
from typing import List, Optional

import jwt

JWKS_URL = os.getenv("KEYCLOAK_JWKS_URL", "http://127.0.0.1:18082/realms/quant/protocol/openid-connect/certs")
ENABLED = os.getenv("MARKETS_LAN_ACCESS", "0") == "1"
REQUIRED_ROLE = os.getenv("LAN_REQUIRED_ROLE", "quant-read").strip()
EXPECTED_ISSUER = os.getenv("KEYCLOAK_ISSUER", "").strip()
_jwks: Optional[jwt.PyJWKClient] = None


def parse_allowed_cidrs(raw: str) -> List[ipaddress._BaseNetwork]:
    nets: List[ipaddress._BaseNetwork] = []
    for part in (raw or "").split(","):
        s = part.strip()
        if not s:
            continue
        try:
            nets.append(ipaddress.ip_network(s, strict=False))
        except ValueError:
            continue
    return nets


ALLOWED_CIDRS: List[ipaddress._BaseNetwork] = parse_allowed_cidrs(os.getenv("LAN_ALLOWED_CIDRS", ""))


def is_home_network(host: Optional[str]) -> bool:
    try:
        ip = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    if not (ip.is_private and not ip.is_loopback):
        return False
    if ALLOWED_CIDRS:
        return any(ip in net for net in ALLOWED_CIDRS)
    return True


def token_from(authorization: Optional[str], cookie: Optional[str]) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None
    return cookie or None


def valid(token: Optional[str]) -> bool:
    global _jwks
    if not token:
        return False
    try:
        if _jwks is None:
            _jwks = jwt.PyJWKClient(JWKS_URL, cache_keys=True, lifespan=3600)
        key = _jwks.get_signing_key_from_jwt(token).key
        decode_kwargs: dict = {"algorithms": ["RS256"], "options": {"verify_aud": False, "require": ["exp"]}}
        if EXPECTED_ISSUER:
            decode_kwargs["issuer"] = EXPECTED_ISSUER
        claims = jwt.decode(token, key, **decode_kwargs)
        if REQUIRED_ROLE:
            roles = (claims.get("realm_access") or {}).get("roles") or []
            if REQUIRED_ROLE not in roles:
                return False
        return True
    except Exception:  # noqa: BLE001 - any failure (bad signature, expired, missing role, Keycloak down) means no
        return False


def allowed(host: Optional[str], authorization: Optional[str], cookie: Optional[str]) -> bool:
    return ENABLED and is_home_network(host) and valid(token_from(authorization, cookie))
