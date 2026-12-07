"""Store API credentials in a supported operating-system credential vault."""
from __future__ import annotations

import platform
from typing import Iterable


SERVICE_NAME = "Local Quant Research"
_SECURE_BACKEND_MARKERS = (
    "keyring.backends.macos",
    "keyring.backends.windows",
    "keyring.backends.wincred",
    "keyring.backends.secretservice",
    "keyring.backends.libsecret",
    "keyring.backends.kwallet",
)


class CredentialStoreError(RuntimeError):
    """Raised when a secure system credential store is unavailable."""


def _is_secure_backend(backend: object) -> bool:
    module_name = type(backend).__module__.casefold()
    return any(marker in module_name for marker in _SECURE_BACKEND_MARKERS)


def _unavailable_message() -> str:
    if platform.system() == "Linux":
        return (
            "Aucun trousseau Linux sécurisé actif. Démarrez une session graphique avec Secret Service "
            "(GNOME Keyring ou KeePassXC Secret Service), installez les composants SecretStorage/libsecret "
            "de votre distribution, puis relancez l'application. Aucune clé ne sera écrite en clair."
        )
    return (
        "Aucun trousseau système sécurisé compatible n'est actif. Vérifiez que le trousseau macOS ou "
        "le Gestionnaire d'identifiants Windows est disponible. Aucune clé ne sera écrite en clair."
    )


def _secure_keyring():
    try:
        import keyring
        backend = keyring.get_keyring()
    except Exception as exc:
        raise CredentialStoreError("Le trousseau sécurisé du système est indisponible.") from exc

    module_name = type(backend).__module__.casefold()
    if "keyring.backends.chainer" in module_name:
        try:
            candidates = list(type(backend).backends)
        except Exception as exc:
            raise CredentialStoreError(_unavailable_message()) from exc
        # ChainerBackend writes to the first backend that accepts the entry.
        # Only allow it when every member is a recognized OS credential vault.
        if not candidates or not all(_is_secure_backend(item) for item in candidates):
            raise CredentialStoreError(_unavailable_message())
    elif not _is_secure_backend(backend):
        raise CredentialStoreError(_unavailable_message())
    return keyring, backend


def backend_label() -> str:
    _, backend = _secure_keyring()
    module_name = type(backend).__module__.casefold()
    if "keyring.backends.chainer" in module_name:
        return "Trousseau système sécurisé (enchaînement de coffres natifs)"
    if "macos" in module_name:
        return "Trousseau macOS"
    if "windows" in module_name or "wincred" in module_name:
        return "Gestionnaire d'identifiants Windows"
    if "secretservice" in module_name:
        return "Trousseau Secret Service"
    if "libsecret" in module_name:
        return "Trousseau libsecret"
    if "kwallet" in module_name:
        return "KWallet"
    return "Trousseau système"


def load_credentials(names: Iterable[str]) -> dict[str, str]:
    keyring, _ = _secure_keyring()
    result: dict[str, str] = {}
    try:
        for name in names:
            value = keyring.get_password(SERVICE_NAME, name)
            if value:
                result[name] = value
    except Exception as exc:
        raise CredentialStoreError("Impossible de lire le trousseau sécurisé du système.") from exc
    return result


def save_credential(name: str, value: str) -> None:
    keyring, _ = _secure_keyring()
    try:
        keyring.set_password(SERVICE_NAME, name, value)
    except Exception as exc:
        raise CredentialStoreError("Impossible d'enregistrer cette clé dans le trousseau système.") from exc


def delete_credential(name: str) -> None:
    keyring, _ = _secure_keyring()
    try:
        keyring.delete_password(SERVICE_NAME, name)
    except keyring.errors.PasswordDeleteError:
        try:
            if keyring.get_password(SERVICE_NAME, name):
                raise CredentialStoreError("La suppression de cette clé a échoué.")
        except CredentialStoreError:
            raise
        except Exception as exc:
            raise CredentialStoreError("Impossible de vérifier la suppression dans le trousseau.") from exc
    except Exception as exc:
        raise CredentialStoreError("Impossible de supprimer cette clé du trousseau système.") from exc
