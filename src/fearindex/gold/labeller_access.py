"""Access code for the labeller when it is served on the home network (`gold label --lan`).

The CLI generates a fresh random code per start and passes it to Streamlit in the environment;
the page renders nothing unless the URL carries `?code=<that code>`. On localhost-only starts no
code is set and the check is skipped.
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping

ACCESS_CODE_ENV = "FEARINDEX_GOLD_CODE"


def access_allowed(env: Mapping[str, str], given: str | None) -> bool:
    expected = env.get(ACCESS_CODE_ENV)
    if not expected:
        return True
    return given is not None and hmac.compare_digest(given.encode(), expected.encode())
