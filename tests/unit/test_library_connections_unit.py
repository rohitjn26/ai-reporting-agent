"""Unit tests for library/app.py's password encryption — pure functions, no DB,
no live server. Loaded standalone via the library_app_mod fixture (tests/conftest.py).
"""


def test_encrypt_then_decrypt_round_trips(library_app_mod):
    token = library_app_mod._encrypt_password("super-secret-password")
    assert library_app_mod._decrypt_password(token) == "super-secret-password"


def test_encrypted_token_is_not_the_plaintext(library_app_mod):
    token = library_app_mod._encrypt_password("super-secret-password")
    assert b"super-secret-password" not in token


def test_different_passwords_encrypt_differently(library_app_mod):
    a = library_app_mod._encrypt_password("password-one")
    b = library_app_mod._encrypt_password("password-two")
    assert a != b
