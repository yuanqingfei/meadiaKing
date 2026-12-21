"""HTTP server should not log client disconnects as server failures."""
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

from mediaking.server import MediaKingHTTPServer, MediaKingRequestHandler


def test_handler_swallows_connection_abort_while_reading_request():
    handler = MediaKingRequestHandler.__new__(MediaKingRequestHandler)
    handler.close_connection = False
    with patch.object(BaseHTTPRequestHandler, "handle_one_request",
                      side_effect=ConnectionAbortedError(10053, "software caused connection abort")):
        handler.handle_one_request()
    assert handler.close_connection is True


def test_server_handle_error_ignores_client_disconnect(capsys):
    server = MediaKingHTTPServer.__new__(MediaKingHTTPServer)
    try:
        raise ConnectionResetError(10054, "connection reset by peer")
    except ConnectionResetError:
        server.handle_error(None, ("127.0.0.1", 12345))
    assert capsys.readouterr().err == ""
