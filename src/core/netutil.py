"""ネットワーク関連の小さなユーティリティ"""
import asyncio
import socket

from loguru import logger


def serve_in_selector_loop(server) -> None:
    """uvicorn.Server を Selector ループで動かす（ダッシュボード用の別スレッドから呼ぶ）。

    Windows 既定の Proactor ループは、accept で OSError（WinError 64: クライアントが
    受け付け途中で切断）が1回起きると待受ソケットを閉じる（asyncio/proactor_events.py の
    sock.close()）。プロセスは生きたまま 8080 だけが消える（2026-12-07 14時台の実例）。
    Selector ループは同じエラーを記録して無視し、待受を続ける。
    """
    loop = asyncio.SelectorEventLoop()
    try:
        loop.run_until_complete(server.serve())
    except BaseException:
        logger.exception("ダッシュボード（uvicorn）が停止しました")
        raise
    finally:
        loop.close()


def is_port_available(host: str, port: int) -> bool:
    """指定 host:port が空いているか確認する。

    実際にバインドを試して即座に閉じる。SO_REUSEADDR は付けない。
    Windowsでは SO_REUSEADDR を付けると、既に他プロセスがLISTEN中のポートにも
    bind が成功してしまう（いわゆるポート割り込み）ことがあり、誤って
    「空いている」と判定してしまうため。
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError:
            return False
        return True
