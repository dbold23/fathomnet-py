# licenses.py (fathomnet-py)
from typing import List

from fathomnet import dto
from fathomnet.api import SESSION, EndpointManager


class Licenses(EndpointManager):
    PATH = "licenses"


def find_all() -> List[dto.LicenseDTO]:
    """Get the licence catalog: every licence the server recognises, and which of them a new
    contribution may be created under."""
    res_json = Licenses.get("")
    return list(map(dto.LicenseDTO.from_dict, res_json))


def supported() -> bool:
    """Whether this server records licences at all.

    A deployment older than the granular-licensing work has no ``/licenses`` endpoint and sends no
    ``imageLicense`` or ``annotationLicense`` on anything. Against such a server every row looks
    unlicensed, which is indistinguishable from a row somebody genuinely failed to license -- and
    the two call for opposite responses. This is the discriminator.

    Deliberately NOT ``try: find_all() except ValueError``. ``EndpointManager.request`` maps every
    4xx to a ``ValueError`` with the same type, so catching it would swallow a 401 or a malformed
    request and report "this server is old", sending the caller to fix the wrong thing. The
    question here is exactly "is the status 404", so it asks that.

    Uses the manager's own ``url()`` and the shared session so it honours ``FATHOMNET_API_URL``
    and any auth or proxy configuration already on it.
    """
    res = SESSION.get(Licenses.url(""))
    if res.status_code == 404:
        return False
    res.raise_for_status()  # anything else is a real failure and must not read as "unsupported"
    return True
