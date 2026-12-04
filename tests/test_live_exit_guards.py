"""ライブの損切りチェック: 手売りで減った株数までしか売らない・未ログイン中は動かない（2026-12-04）。"""
from unittest.mock import MagicMock, patch

import src.core.scheduler as scheduler_mod
from src.services.trading import TradingServices


def _run(cap, expired=False):
    client, risk, order_mgr = MagicMock(), MagicMock(), MagicMock()
    risk.evaluate_exit.return_value = (True, "trailing_stop")
    order_mgr.broker_qty_cap.return_value = cap
    client.get_board.return_value = {"CurrentPrice": 1032}
    with patch("src.services.trading.cfg") as cfg_mock:
        cfg_mock.get_section.return_value = {"mode": "live"}
        svc = TradingServices(client, risk, order_mgr)
    with patch.object(scheduler_mod.TradingScheduler, "is_market_open", return_value=True), \
         patch("src.services.trading.broker_auth.is_expired", return_value=expired), \
         patch("src.services.trading.watchlist_store") as wl, \
         patch("src.services.trading._held_symbols", return_value=[]), \
         patch("src.services.trading._get_position_qty", return_value=200), \
         patch("src.services.trading._position_avg_cost", return_value=982.0), \
         patch("src.services.trading.alert"):
        wl.get_codes.return_value = ["4425"]
        svc.stop_loss_check()
    return order_mgr, client


def test_sells_only_what_broker_holds():
    order_mgr, _ = _run(cap=100)
    order_mgr.sell_market.assert_called_once_with("4425", 100, reason="trailing_stop")


def test_skips_when_broker_holds_none():
    order_mgr, client = _run(cap=0)
    order_mgr.sell_market.assert_not_called()
    client.get_board.assert_not_called()


def test_no_drift_sells_db_qty():
    order_mgr, _ = _run(cap=None)
    order_mgr.sell_market.assert_called_once_with("4425", 200, reason="trailing_stop")


def test_expired_auth_does_nothing():
    order_mgr, client = _run(cap=None, expired=True)
    client.get_board.assert_not_called()
    order_mgr.sell_market.assert_not_called()
