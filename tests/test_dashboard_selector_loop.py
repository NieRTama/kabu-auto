"""ダッシュボードを Selector ループで動かすことのテスト（2026-12-07、WinError 64 で 8080 が消えた件）。"""
import asyncio
import socket
import threading
import time
import urllib.request

import uvicorn

from src.core.netutil import serve_in_selector_loop


def test_dashboard_runs_on_selector_loop_and_serves():
    seen = {}

    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        seen["loop"] = type(asyncio.get_running_loop())
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app=app, host="127.0.0.1", port=port,
                                           log_level="warning", lifespan="off"))
    t = threading.Thread(target=serve_in_selector_loop, args=(server,), daemon=True)
    t.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read()
        assert body == b"ok"
        # Proactor は accept 失敗で待受ソケットを閉じる。Selector で動いていること
        assert issubclass(seen["loop"], asyncio.SelectorEventLoop)
    finally:
        server.should_exit = True
        t.join(timeout=10)
    assert not t.is_alive()
