import os
import sys
import time
import unittest
from unittest import mock

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import service_auth  # noqa: E402
from markets import lan_auth  # noqa: E402


class _Key:
    def __init__(self, key):
        self.key = key


class _Jwks:
    def __init__(self, key):
        self.k = key

    def get_signing_key_from_jwt(self, token):
        return _Key(self.k)


class LanAuthTest(unittest.TestCase):
    def setUp(self):
        self.priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        lan_auth._jwks = _Jwks(self.priv.public_key())
        lan_auth.ENABLED = True
        lan_auth.ALLOWED_CIDRS = []
        lan_auth.REQUIRED_ROLE = "quant-read"
        lan_auth.EXPECTED_ISSUER = ""

    def tearDown(self):
        lan_auth._jwks = None
        lan_auth.ENABLED = False
        lan_auth.ALLOWED_CIDRS = []
        lan_auth.REQUIRED_ROLE = "quant-read"
        lan_auth.EXPECTED_ISSUER = ""

    def token(self, exp_in=300, key=None, roles=("quant-read",), iss=None):
        payload = {"sub": "u", "exp": int(time.time()) + exp_in}
        if roles is not None:
            payload["realm_access"] = {"roles": list(roles)}
        if iss is not None:
            payload["iss"] = iss
        return jwt.encode(payload, key or self.priv, algorithm="RS256")

    def test_home_network_with_a_valid_token(self):
        t = self.token()
        self.assertTrue(lan_auth.allowed("192.168.1.42", f"Bearer {t}", None))
        self.assertTrue(lan_auth.allowed("10.0.0.7", None, t))                 # the cookie, for the iframes

    def test_refused(self):
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.assertFalse(lan_auth.allowed("192.168.1.42", None, None))                          # no token
        self.assertFalse(lan_auth.allowed("192.168.1.42", None, self.token(exp_in=-10)))        # expired
        self.assertFalse(lan_auth.allowed("192.168.1.42", None, self.token(key=other)))         # not the realm's key
        self.assertFalse(lan_auth.allowed("192.168.1.42", None, "not-a-jwt"))
        self.assertFalse(lan_auth.allowed("100.101.2.3", None, self.token()))                   # tailnet stays out
        self.assertFalse(lan_auth.allowed("8.8.8.8", None, self.token()))                       # public
        self.assertFalse(lan_auth.allowed("192.168.1.42", None, self.token(roles=[])))          # missing quant-read
        self.assertFalse(lan_auth.allowed("192.168.1.42", None, self.token(roles=None)))

    def test_cidr_allowlist_and_issuer_enforcement(self):
        t = self.token(iss="http://127.0.0.1:18082/realms/quant")
        lan_auth.ALLOWED_CIDRS = lan_auth.parse_allowed_cidrs("192.168.1.0/24")
        lan_auth.EXPECTED_ISSUER = "http://127.0.0.1:18082/realms/quant"

        self.assertTrue(lan_auth.allowed("192.168.1.88", None, t))
        self.assertFalse(lan_auth.allowed("10.0.0.7", None, t))                                 # private but outside CIDR
        bad_iss = self.token(iss="http://evil.local/realms/quant")
        self.assertFalse(lan_auth.allowed("192.168.1.88", None, bad_iss))


class ServiceAuthTest(unittest.TestCase):
    def setUp(self):
        service_auth.invalidate()

    def tearDown(self):
        service_auth.invalidate()

    def test_caches_and_invalidates_token(self):
        with mock.patch.object(service_auth, "CLIENT_SECRET", "sec"), \
             mock.patch.object(service_auth, "_fetch", side_effect=[("tok-1", time.time() + 300), ("tok-2", time.time() + 300)]) as m_fetch:
            self.assertEqual(service_auth.auth_headers(), {"Authorization": "Bearer tok-1"})
            self.assertEqual(service_auth.get_token(), "tok-1")
            self.assertEqual(m_fetch.call_count, 1)
            service_auth.invalidate()
            self.assertEqual(service_auth.auth_headers(), {"Authorization": "Bearer tok-2"})
            self.assertEqual(m_fetch.call_count, 2)


if __name__ == "__main__":
    unittest.main()
