"""ズレをブローカーに合わせる（手で売買したとき用。2026-12-04、4425 を手売り）。"""
from datetime import datetime

from tests.test_position_drift_reconcile import _make_om, isolated_db  # noqa: F401
from src.data.database import Position, Trade, get_session
from src.execution import lots


def _hold(symbol="4425", qty=100, price=982.0):
    with get_session() as s:
        lots.record_buy_fill(s, 0, symbol, qty, price, datetime(2026, 11, 19, 9, 5), "test")
        lots.rebuild_position(s, symbol)
        s.commit()


def _order(oid, side, qty, price, symbol="4425"):
    return {"ID": oid, "Symbol": symbol, "Side": side, "CashMargin": 1, "State": 5, "CumQty": qty,
            "Details": [{"RecType": 8, "Qty": qty, "Price": price,
                         "ExecutionDay": "2026-12-04T11:13:56.72+09:00"}]}


def _qty(symbol="4425"):
    with get_session() as s:
        return s.query(Position).filter_by(symbol=symbol).one().quantity


def test_manual_sell_imported_with_real_price(isolated_db):
    _hold()
    with _make_om("live") as (om, client):
        client.get_positions.return_value = []
        client.get_orders.return_value = [_order("20261204A01N51700371", "1", 100, 1056)]
        r = om.sync_positions_with_broker()
        assert r["drift_after"] == []
        assert om.sync_positions_with_broker()["imported"] == []  # 2回押しても二重に取り込まない
    assert _qty() == 0
    with get_session() as s:
        t = s.query(Trade).filter_by(order_id="20261204A01N51700371").one()
        assert (t.side, t.status, t.filled_price, t.pnl) == ("SELL", "FILLED", 1056, 7400)
        assert t.filled_at == datetime(2026, 12, 4, 11, 13, 56, 720000)


def test_unknown_sell_adjusted_at_cost(isolated_db):
    _hold()
    with _make_om("live") as (om, client):
        client.get_positions.return_value = []
        client.get_orders.return_value = []  # 前日以前の手売りで /orders に残っていない
        r = om.sync_positions_with_broker()
    assert r["drift_after"] == [] and r["adjusted"][0]["symbol"] == "4425"
    assert _qty() == 0
    with get_session() as s:
        t = s.query(Trade).filter(Trade.order_id.like("SYNC-4425-%")).one()
        assert (t.side, t.filled_price, t.pnl) == ("SELL", 982, 0)


def test_manual_buy_imported(isolated_db):
    with _make_om("live") as (om, client):
        client.get_positions.return_value = [{"Symbol": "7203", "LeavesQty": 100, "Price": 3000}]
        client.get_orders.return_value = [_order("B1", "2", 100, 3000, symbol="7203")]
        r = om.sync_positions_with_broker()
    assert r["drift_after"] == [] and r["imported"][0]["order_id"] == "B1"
    assert _qty("7203") == 100


def test_skips_adjust_when_order_price_unknown(isolated_db):
    # 約定はあるのに単価が取れない注文を調整すると、後で取り込んだときに二重計上になる
    _hold()
    o = _order("M1", "1", 100, 1056)
    o["Details"] = []
    o["Price"] = 0
    with _make_om("live") as (om, client):
        client.get_positions.return_value = []
        client.get_orders.return_value = [o]
        r = om.sync_positions_with_broker()
    assert r["imported"] == [] and r["adjusted"] == [] and r["drift_after"][0]["symbol"] == "4425"


def test_margin_position_not_adjusted_as_cash(isolated_db):
    with _make_om("live") as (om, client):
        client.get_positions.return_value = [{"Symbol": "7203", "LeavesQty": 100, "Price": 3000,
                                              "Side": "1", "MarginTradeType": 1}]
        client.get_orders.return_value = []
        r = om.sync_positions_with_broker()
    assert r["adjusted"] == [] and r["drift_after"][0]["symbol"] == "7203"


def test_just_filled_order_not_imported(isolated_db):
    # 送信直後でまだ記録していない kabu-auto 自身の注文を、手の注文と取り違えない
    from src.core import clock
    _hold()
    o = _order("BOT1", "1", 100, 1056)
    o["Details"][0]["ExecutionDay"] = clock.now().isoformat()
    with _make_om("live") as (om, client):
        client.get_positions.return_value = []
        client.get_orders.return_value = [o]
        r = om.sync_positions_with_broker()
    assert r["imported"] == [] and r["adjusted"] == []
