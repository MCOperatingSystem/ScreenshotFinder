import urllib.error

from screenshotfinder.messages import parse_center, plain_error


def test_center():
    assert parse_center("100, -250") == (100, -250)
    assert parse_center("100 -250") == (100, -250)
    assert parse_center("100.5 64 -250.9") == (100, -250)
    assert parse_center("") is None
    assert parse_center("here") is None


def test_errors_are_plain():
    assert "internet" in plain_error(urllib.error.URLError("down"), "1.21.4")
    assert "Pick one" in plain_error(ValueError("unknown Minecraft version 9.9"), "9.9")
    assert "Traceback" not in plain_error(KeyError("x"), "latest")
