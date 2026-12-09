"""
リスク管理モジュール
- 1銘柄あたりの最大投資額
- 損切りライン
- 最大保有銘柄数
- セクター集中制限
- ギャップリスク考慮
"""
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from pathlib import Path

from loguru import logger
from sqlalchemy import func, select

from src.core import broker_auth
from src.core import clock
from src.core import config as cfg
from src.core import halt
from src.data.database import Fill, Position, Trade, get_session
from src.data.market_data import latest_closes
from src.execution import order_status as st

# 東証の売買単位。単元未満は発注できないため、1銘柄あたりの投資上限が
# 「株価 × 100」に満たない銘柄は買えない（買える株数が0になる）。
LOT_SIZE = 100

# 置くと損切り・保有期限の売りと、取得単価を下回る売りを止める（本体の再起動不要。消せば再開）
STOP_LOSS_PAUSE = Path(__file__).resolve().parents[2] / "data" / "stop_loss.pause"
# pause 中の成行の退出は、取得単価よりこの割合以上高いときだけ出す（成行の約定のずれで損にしない）
PAUSE_EXIT_MARGIN = 0.005


def loss_sell_paused(symbol: str, price: float) -> bool:
    """data/stop_loss.pause がある間に、取得単価を下回る値で売ろうとしているか。

    2026-11-19: 損切りを止めていても、売りシグナル（8053、-17,630円）と建値撤退（2353、-90円）が
    含み損のまま売っていた。ユーザー指示で、pause 中は損が出る売りをすべて止める。
    """
    if not STOP_LOSS_PAUSE.exists():
        return False
    with get_session() as session:
        avg_cost = session.scalar(select(Position.avg_cost).where(Position.symbol == symbol))
    return bool(avg_cost) and price < avg_cost


@dataclass
class RiskSnapshot:
    """リスク判定に必要なDB読取を1回にまとめたスナップショット（P2-6）。

    validate_buy() は can_place_order / check_max_positions / calc_position_size /
    check_sector_concentration を続けて呼び、それぞれが positions / 未約定BUY / 未解決数 /
    最新終値を重複して問い合わせていた。発注判定の途中で口座状態がバラバラに変わる
    （バッチ非整合）のも避けたいため、判定開始時に一括取得した本スナップショットを各チェックへ
    渡す。snapshot を渡さない呼び出しは従来どおり個別にDBを引く（後方互換）。
    """
    positions: list = field(default_factory=list)       # quantity>0 の Position
    open_buys: list = field(default_factory=list)        # 未約定BUYの Trade
    pos_sector: dict = field(default_factory=dict)       # symbol→sector（全Position）
    unresolved_count: int = 0
    closes: dict = field(default_factory=dict)           # symbol→最新終値


class RiskManager:
    # get_current_prices() のリアルタイム価格キャッシュのTTL（秒）。
    # 2026-09-11実例: ダッシュボードの /api/positions と /api/pnl_enhanced_summary が
    # それぞれ独立に price_fn（=ブローカーの get_board REST呼び出し）を呼び、
    # フロントエンドがこの2つを10秒ごとに Promise.all で同時実行するため、同じ保有銘柄に
    # 10秒ごとに最低2重のAPI呼び出しが発生していた。ここに朝/後場の売買判定ループの
    # get_board 呼び出しが重なり、kabuステーションAPIの実行回数制限（Code=4001006）に
    # 達して429が多発した（直近15分で495件の警告）。
    # TTLはダッシュボードのポーリング間隔（10秒）より十分短くし、次のポーリングサイクルでは
    # 必ず新しい値を取ることでリアルタイム性を大きく損なわない範囲に留める。
    _PRICE_CACHE_TTL_SEC = 5.0
    # 場外（昼休み・大引け後・休場日）のTTL。2026-10-27: 場外は値が動かないのに、
    # health_check（平日8-23時15分毎）・ダッシュボード（10秒毎）・レポートが板を叩き続けていた。
    # 無期限にしないのは、大引け直後に取った値が終値確定前のまま翌朝まで残らないようにするため。
    _PRICE_CACHE_TTL_CLOSED_SEC = 1800.0

    @staticmethod
    def _price_cache_ttl() -> float:
        from src.core.scheduler import TradingScheduler  # 循環importを避けて遅延import
        if TradingScheduler.is_market_open():
            return RiskManager._PRICE_CACHE_TTL_SEC
        return RiskManager._PRICE_CACHE_TTL_CLOSED_SEC

    def __init__(self, price_fn: Optional[Callable[[list[str]], dict[str, float]]] = None):
        """
        price_fn: 銘柄コードのリストを受け取り {symbol: 現在値} を返す関数。
        ブローカーのリアルタイム板から現在値を取ってくる想定（main.py で
        client.get_board() を束ねて注入する）。None（既定）なら従来どおり
        OHLCV終値のみで含み損益・集中度を計算する（paper運用等）。

        2026-09-09 追加。OHLCV終値だけで含み損益を計算していたところ、実際は
        +7,100円の含み益があるのに-440円の含み損と表示される事故が発生した。
        yfinanceの`end`引数が排他的なため、日次データ更新は「前営業日」までしか
        入らず、配信遅延を挟むと「前々営業日」まで遡ることもある
        （§get_current_prices docstring参照）。
        """
        self._daily_order_count = 0
        self._daily_loss_yen = 0.0
        self._conf = cfg.get_section("trading")
        self._price_fn = price_fn
        self._price_cache: dict[str, tuple[float, float]] = {}  # symbol -> (price,取得時刻)

    def reset_daily_counters(self) -> None:
        self._daily_order_count = 0
        self._daily_loss_yen = 0.0

    def restore_daily_state(self) -> None:
        """起動時に当日の注文数・実現損失をDBから復元する。

        日次カウンタはメモリ上のみのため、当日損失上限に達して停止した後に
        プロセスを再起動するとセーフティが消えてしまう。これを防ぐため、
        当日（JST）約定済みTradeから注文数と損失額を再構築する。
        """
        today = clock.today()
        with get_session() as session:
            trades = session.scalars(
                select(Trade).where(Trade.filled_at.isnot(None))
            ).all()
            order_count = 0
            loss_yen = 0.0
            for t in trades:
                if t.filled_at and t.filled_at.date() == today:
                    order_count += 1
                    if t.pnl is not None and t.pnl < 0:
                        loss_yen += abs(t.pnl)
        self._daily_order_count = order_count
        self._daily_loss_yen = loss_yen
        if order_count or loss_yen:
            logger.info(
                f"日次リスク状態を復元: 当日注文数={order_count} 当日実現損失={loss_yen:,.0f}円"
            )

    def record_loss(self, pnl: float) -> None:
        """損益を記録する（損失のみ累積）"""
        if pnl < 0:
            self._daily_loss_yen += abs(pnl)

    def get_current_prices(self, symbols: list[str]) -> dict[str, float]:
        """保有銘柄の「今の価格」を返す（含み損益・セクター集中度の判定に使う）。

        ブローカーのリアルタイム板（price_fn）を優先し、取得できなかった銘柄
        （price_fn未注入のpaper運用・API障害・price_fnが対応しない銘柄）だけ
        OHLCV終値へフォールバックする。

        2026-09-09 実例: OHLCV終値だけを使っていたとき、実際の保有3銘柄
        （9432/9434/3387）で合計 -440円（含み損）と表示されたが、ブローカーの
        リアルタイム現在値で計算すると実際は +7,100円（含み益）だった。
        原因は yfinance の `end` 引数が排他的なため、日次データ更新
        （毎日16:00）でも「前営業日」までのローソク足しか入らないこと
        （配信遅延を挟むと前々営業日まで遡ることもある）。kabu-autoは
        既にkabuステーションAPIに接続していて板情報を持っているのに、
        含み損益の計算だけがそれを一切使っていなかった。
        """
        if not symbols:
            return {}
        prices: dict[str, float] = {}
        if self._price_fn is not None:
            now = time.monotonic()
            ttl = self._price_cache_ttl()
            to_fetch = []
            for s in symbols:
                cached = self._price_cache.get(s)
                if cached is not None and now - cached[1] < ttl:
                    prices[s] = cached[0]
                else:
                    to_fetch.append(s)
            if to_fetch:
                try:
                    fetched = dict(self._price_fn(to_fetch))
                    for s, p in fetched.items():
                        if p:
                            self._price_cache[s] = (p, now)
                    prices.update(fetched)
                except Exception as e:
                    logger.warning(f"現在値のリアルタイム取得に失敗（終値で代用します）: {e}")
        missing = [s for s in symbols if not prices.get(s)]
        if missing:
            prices.update(latest_closes(missing))
        return prices

    def build_snapshot(self) -> RiskSnapshot:
        """リスク判定に必要なDB読取を1回のセッションでまとめて取得する（P2-6）。"""
        with get_session() as session:
            positions = list(session.scalars(
                select(Position).where(Position.quantity > 0)
            ).all())
            open_buys = list(session.scalars(
                select(Trade).where(
                    Trade.side == "BUY",
                    Trade.status.in_(tuple(st.OPEN_STATUSES)),
                )
            ).all())
            pos_sector = {p.symbol: p.sector for p in session.scalars(select(Position)).all()}
            unresolved = session.scalar(
                select(func.count(Trade.id)).where(
                    Trade.status.in_(tuple(st.UNRESOLVED_STATUSES))
                )
            ) or 0
        closes = self.get_current_prices([p.symbol for p in positions])
        return RiskSnapshot(
            positions=positions, open_buys=open_buys, pos_sector=pos_sector,
            unresolved_count=unresolved, closes=closes,
        )

    def current_daily_loss(self) -> float:
        """当日の累積実現損失（円・正の値）。異常監視・可視化用。"""
        return self._daily_loss_yen

    def daily_loss_limit(self) -> float:
        """当日損失上限（円。0 で無効）。"""
        return self._conf.get("max_daily_loss", 0)

    def unrealized_pnl(self, snapshot: Optional[RiskSnapshot] = None) -> float:
        """保有建玉の含み損益（円・正=含み益 / 負=含み損）を返す。

        価格は `get_current_prices()` 経由で取得する（price_fn注入時はブローカーの
        リアルタイム現在値優先、無ければOHLCV終値）。price_fnもOHLCV終値も
        取得できない銘柄は損益0扱いで合計から除外する（avg_costで代用すると
        常に0になり「データが無い」ことを隠してしまうため）。除外した銘柄は
        `unpriced_symbols()` で検知できるようにし、health.py がこれを警告として
        表面化する（合計ドローダウンが静かに過小評価されたままにならないようにするため。
        レビュー再指摘 Critical）。
        """
        total, _unpriced = self._unrealized_pnl_with_gaps(snapshot)
        return total

    def unpriced_symbols(self, snapshot: Optional[RiskSnapshot] = None) -> list[str]:
        """保有中だが最新終値が取得できず、含み損益の計算から除外されている銘柄一覧。"""
        _total, unpriced = self._unrealized_pnl_with_gaps(snapshot)
        return unpriced

    def _unrealized_pnl_with_gaps(
        self, snapshot: Optional[RiskSnapshot] = None
    ) -> tuple[float, list[str]]:
        if snapshot is not None:
            positions = snapshot.positions
            closes = snapshot.closes
        else:
            with get_session() as session:
                positions = list(session.scalars(
                    select(Position).where(Position.quantity > 0)
                ).all())
            closes = self.get_current_prices([p.symbol for p in positions])
        total = 0.0
        unpriced: list[str] = []
        for p in positions:
            close = closes.get(p.symbol)
            if close and p.avg_cost:
                total += (close - p.avg_cost) * p.quantity
            elif p.avg_cost:
                unpriced.append(p.symbol)
        return total, unpriced

    def current_total_drawdown(self, snapshot: Optional[RiskSnapshot] = None) -> float:
        """当日の合計ドローダウン（円・正の値）= 実現損失 + 現在の含み損。

        実現損失だけでは「決済前の大きな含み損」を見逃すため（レビュー P0-5）、
        保有建玉の含み損も合算した保守的なドローダウン指標を返す。含み益は
        実現損失を相殺しない（含み益は確定していないため、安全側に倒す）。
        """
        unrealized = self.unrealized_pnl(snapshot)
        return self._daily_loss_yen + max(0.0, -unrealized)

    def is_total_loss_limit_reached(
        self, snapshot: Optional[RiskSnapshot] = None
    ) -> tuple[bool, str]:
        """合計ドローダウン（実現損失+含み損）が上限に達したか。(over_limit, reason) を返す。

        含み損を含めることで、含み損を抱えたまま新規発注を続けてリスクを積み増す事故を
        防ぐ（レビュー P0-5）。発注ゲート(can_place_order)とハルト判定(health)の双方で使う。
        """
        limit = self._conf.get("max_daily_loss", 0)
        if limit <= 0:
            return False, ""
        total = self.current_total_drawdown(snapshot)
        if total >= limit:
            realized = self._daily_loss_yen
            unrealized_loss = max(0.0, -self.unrealized_pnl(snapshot))
            return True, (
                f"当日合計ドローダウン上限({limit:,.0f}円)に達しました"
                f"（実現損失{realized:,.0f}円 + 含み損{unrealized_loss:,.0f}円）"
            )
        return False, ""

    def can_place_order(self, snapshot: Optional[RiskSnapshot] = None) -> tuple[bool, str]:
        """注文可能かチェック。(ok, reason) を返す"""
        # 取引停止スイッチ（kill switch）が ON なら全ての新規発注を抑止する。
        # 損切り・緊急決済は sell_market(reason=...) でこのゲート自体をバイパスするため、
        # 停止中でも退出だけは止まらない（既存リスクを増やさない退出は妨げない方針）。
        if halt.is_halted():
            state = halt.get_state()
            return False, f"取引停止中（kill switch ON）: {state.get('reason') or '手動停止'}"
        # kabuステーションのログイン認証が切れている間は新規発注を抑止する。
        # 認証切れのままでは板・余力・建玉を取得できず、口座状態を誤認したまま
        # 発注することになるため（実際 2026-08-26/27 に終日401のまま稼働していた）。
        # 退出系(sell_market reason=...)はこのゲート自体をバイパスするため止まらない。
        if broker_auth.is_expired():
            return False, "kabuステーションのログイン認証切れ（再ログインが必要です）"
        limit = self._conf.get("daily_order_limit", 100)
        if self._daily_order_count >= limit:
            return False, f"1日の注文上限({limit})に達しました"
        # 実現損失だけでなく含み損も合算した合計ドローダウンで新規発注を抑止する（P0-5）。
        # 退出系(sell_market reason=...)はこのゲート自体をバイパスするため止まらない。
        over, reason = self.is_total_loss_limit_reached(snapshot)
        if over:
            return False, reason
        # 状態不明・キャンセル失敗の注文が残っている間は新規発注を抑止する
        # （実口座と乖離したまま発注すると二重発注・想定外建玉になるため、要人手確認）
        unresolved = (snapshot.unresolved_count if snapshot is not None
                      else self._count_unresolved_orders())
        if unresolved:
            return False, f"未解決の注文が{unresolved}件あります（要確認）"
        return True, ""

    def _count_unresolved_orders(self) -> int:
        """要人手確認の異常注文（UNKNOWN / CANCEL_FAILED）の件数を返す"""
        with get_session() as session:
            return session.scalar(
                select(func.count(Trade.id)).where(
                    Trade.status.in_(tuple(st.UNRESOLVED_STATUSES))
                )
            ) or 0

    def _reserved_buy_by_sector(
        self, snapshot: Optional[RiskSnapshot] = None
    ) -> tuple[float, dict[str, float]]:
        """未約定BUY注文の引当金額 (総額, セクター別内訳) を返す。

        price × 残数（発注数量 - 約定済数量）で算定する。セクターは発注時に記録した
        `Trade.sector` を優先する（新規銘柄はPositionが未作成のため、Position経由の
        解決では漏れる）。`Trade.sector` が無い古いレコードのみPositionへフォールバック。
        """
        if snapshot is not None:
            trades = snapshot.open_buys
            pos_sector = snapshot.pos_sector
        else:
            with get_session() as session:
                trades = session.scalars(
                    select(Trade).where(
                        Trade.side == "BUY",
                        Trade.status.in_(tuple(st.OPEN_STATUSES)),
                    )
                ).all()
                pos_sector = {
                    p.symbol: p.sector
                    for p in session.scalars(select(Position)).all()
                }
        total = 0.0
        by_sector: dict[str, float] = {}
        for t in trades:
            remaining = (t.quantity or 0) - (t.filled_quantity or 0)
            if remaining <= 0 or not t.price:
                continue
            notional = t.price * remaining
            total += notional
            sec = t.sector or pos_sector.get(t.symbol)
            if sec:
                by_sector[sec] = by_sector.get(sec, 0.0) + notional
        return total, by_sector

    def increment_order_count(self) -> None:
        self._daily_order_count += 1

    def _explain_zero_size(self, symbol: str, price: float, cash_balance: float,
                           snapshot: Optional[RiskSnapshot] = None) -> str:
        """買える株数が0になった理由を数字つきで説明する。

        従来は一律「余力不足」と記録していたが、実際の原因はほぼ
        「**単元の必要額が1銘柄あたりの上限を超えている**」であり、口座の現金が
        足りないわけではない。2026-09-03 に余力484,005円がありながら候補8銘柄が
        すべてこの理由で見送られ、ログを見ても資金不足としか読めなかった。
        原因が枠なのか現金なのかで打つ手（比率の見直し／入金）が変わるため書き分ける。

        2026-09-09 追記: 既存保有分（held_value）を差し引いた「残り枠」も理由になり得る
        （後場スロットの買い増し許可に伴い、上限を使い切った保有銘柄が該当する）。
        こちらも held_value を明示して区別する（そうしないと「必要株数を算出できません」
        という無内容な文面に戻ってしまう＝2026-09-03 に潰したのと同型の問題）。
        """
        if price <= 0:
            return f"価格を取得できません: {symbol}"
        budget = self.position_budget(cash_balance, snapshot)
        held_value = self._held_value(symbol, price, snapshot)
        remaining = max(0.0, budget - held_value)
        lot_cost = price * LOT_SIZE
        ratio = self._conf.get("max_position_ratio", 0.20)
        if remaining >= lot_cost:      # 論理上ここには来ないが、取り違えを防ぐ保険
            return f"必要株数を算出できません: {symbol}"
        if held_value > 0:
            return (
                f"単元({LOT_SIZE}株)の必要額 {lot_cost:,.0f}円 が1銘柄上限の残り枠 "
                f"{remaining:,.0f}円 を超過（1銘柄上限 {budget:,.0f}円 のうち既存保有評価額 "
                f"{held_value:,.0f}円 を消費済み。株価{price:,.0f}円・上限比率{ratio:.0%}・"
                f"実効余力{cash_balance:,.0f}円）"
            )
        return (
            f"単元({LOT_SIZE}株)の必要額 {lot_cost:,.0f}円 が1銘柄上限 {budget:,.0f}円 を超過"
            f"（株価{price:,.0f}円・上限比率{ratio:.0%}・実効余力{cash_balance:,.0f}円）"
        )

    def reserved_buy_total(self) -> float:
        """未約定BUYの引当総額。"""
        return self._reserved_buy_by_sector()[0]

    def cash_for_sizing(self, wallet_cash: float, committed: float) -> float:
        """position_budget へ渡す余力。同じ回の発注を二重に引かないために使う。

        2026-10-26 実例: 余力188,060円で 93,400円を発注すると、発注ループの減算と未約定引当の
        両方で引かれ、次の候補の上限が 630円になった（本来は47,330円）。position_budget は
        未約定引当 R を必ず引くので、使える額が wallet_cash - max(committed, R) になるよう R を足し戻す。
        committed は「開始時の未約定 + この回の発注額」。ループ中に約定して R が減っても、
        余力の値はループ開始時のままなので committed は引いたままにする。
        """
        reserved = self.reserved_buy_total()
        return wallet_cash - max(committed, reserved) + reserved

    def position_budget(self, cash_balance: float,
                        snapshot: Optional[RiskSnapshot] = None) -> float:
        """1銘柄に投じられる上限額（実効余力 × max_position_ratio）。

        「残余力に対する比率」であることに注意。呼び出し側は購入のたびに
        cash_balance を減らすため、2件目以降の枠は自動的に小さくなる。

        既存保有分は差し引かない（このメソッドは「1銘柄あたりの枠そのもの」を返す。
        保有分の控除は `calc_position_size` / `_explain_zero_size` が `_held_value` で行う）。
        """
        max_ratio = self._conf.get("max_position_ratio", 0.20)
        # 未約定BUYの引当を差し引いた実効余力で上限を計算する
        # （未約定中の多重発注で余力を二重に使う事故を防ぐ。main側の逐次減算と二重で守る）
        reserved, _ = self._reserved_buy_by_sector(snapshot)
        available = max(0.0, cash_balance - reserved)
        return available * max_ratio

    def _held_value(self, symbol: str, price: float,
                    snapshot: Optional[RiskSnapshot] = None) -> float:
        """この銘柄の現在の保有評価額（現在値ベース）。

        2026-09-09 追加。後場スロットが「前日までの保有銘柄への買い増し」を許可した
        ことに伴い、1銘柄あたりの上限（position_budget）から既存保有分を差し引いて
        「残り枠」を出す必要が生じた。**簿価(avg_cost)ではなく引数の現在値で評価する**。
        簿価だと値上がり銘柄の実質的な集中度を過小評価し、値下がり銘柄では過大評価する
        （枠は「今どれだけこの銘柄に資金が寝ているか」を表すべきもののため）。
        """
        if snapshot is not None:
            pos = next((p for p in snapshot.positions if p.symbol == symbol), None)
            qty = pos.quantity if pos else 0
        else:
            with get_session() as session:
                pos = session.scalar(select(Position).where(Position.symbol == symbol))
                qty = pos.quantity if pos else 0
        return qty * price

    def calc_position_size(self, symbol: str, price: float,
                           cash_balance: float,
                           snapshot: Optional[RiskSnapshot] = None) -> int:
        """購入株数を計算する（1銘柄あたりの上限から既存保有分を差し引いた残り枠まで）。

        従来は残余力に対する比率のみで上限額を出しており、既にこの銘柄をいくら
        持っているかを見ていなかった。後場スロットで前日までの保有銘柄への買い増しを
        許可すると、上限いっぱい保有した銘柄へさらに満額買い増そうとしてしまうため、
        既存保有の評価額（現在値ベース。`_held_value`）を上限から差し引く。
        """
        if price <= 0:
            return 0
        max_amount = self.position_budget(cash_balance, snapshot)
        held_value = self._held_value(symbol, price, snapshot)
        remaining_budget = max(0.0, max_amount - held_value)
        units = int(remaining_budget / (price * LOT_SIZE))
        quantity = units * LOT_SIZE
        logger.debug(
            f"{symbol}: 購入可能数={quantity}株 (価格={price:.0f}, 上限={max_amount:.0f}円, "
            f"既存保有評価額={held_value:.0f}円)"
        )
        return quantity

    def check_max_positions(self, candidate_symbol: Optional[str] = None,
                            snapshot: Optional[RiskSnapshot] = None) -> tuple[bool, str]:
        """最大保有銘柄数チェック。

        保有Positionの数だけでなく、未約定BUYの銘柄（まだPosition化されていない
        新規銘柄も含む）も合算した銘柄集合で判定する。保有3/上限4のときに未約定BUYが
        2件あると、どちらも個別には通って合計5銘柄になってしまう抜けを防ぐ
        （再レビュー P1-1）。`candidate_symbol` を渡すと、その銘柄を追加した場合を
        含めて判定する（既に保有/未約定の銘柄であれば集合は増えないため通る）。
        """
        max_pos = self._conf.get("max_positions", 5)
        if snapshot is not None:
            active_symbols = {p.symbol for p in snapshot.positions}
            reserved_symbols = {t.symbol for t in snapshot.open_buys}
        else:
            with get_session() as session:
                active_symbols = {
                    p.symbol for p in session.scalars(
                        select(Position).where(Position.quantity > 0)
                    ).all()
                }
                reserved_symbols = {
                    t.symbol for t in session.scalars(
                        select(Trade).where(
                            Trade.side == "BUY",
                            Trade.status.in_(tuple(st.OPEN_STATUSES)),
                        )
                    ).all()
                }
        after_symbols = active_symbols | reserved_symbols
        if candidate_symbol:
            after_symbols = after_symbols | {candidate_symbol}
        if len(after_symbols) > max_pos:
            return False, f"最大保有銘柄数({max_pos})に達しています"
        return True, ""

    def check_sector_concentration(self, sector: str,
                                   candidate_notional: float = 0.0,
                                   snapshot: Optional[RiskSnapshot] = None,
                                   cash_balance: float = 0.0) -> tuple[bool, str]:
        """同一セクターの集中投資チェック（建玉の時価評価額ベース）。

        銘柄数の比率ではなく、quantity × 最新終値 のエクスポージャー金額で判定する
        （小口1銘柄と大型1銘柄が同じ「1銘柄」として扱われる粗さを避けるため）。
        最新終値が取得できない銘柄は avg_cost（取得平均単価）で代用する。
        `candidate_notional` には**これから出す注文自体の金額**を渡す（再レビュー P1-2）。
        既存保有・未約定BUYの引当だけでは「この注文を加えたら超過する」ケースを
        発注前に弾けないため、判定対象の候補金額も合算してから比較する。

        分母は**総資金（買付余力＋建玉評価額）**。この上限の意図は「資金のN%以上を
        1セクターに集中させない」ことであり、投資済み額を分母にすると意図と食い違う。

        2026-09-04 に判明した実害: 保有が9432の17,260円だけの状態で147,500円の銘柄を
        買おうとすると `147,500 ÷ (17,260 + 147,500) = 89.5%` となり上限55%を超えて
        却下された。**買った瞬間にそのセクターが大半を占めるのは当然**で、保有が
        少ないほど必ず超過する。保有ゼロなら比率は常に100%となり、
        **システムは最初の1銘柄を永久に買えなかった**（上限比率を上げても解決しない）。

        買付余力は建玉に変わるだけで総資金は増減しないため、分母には
        `candidate_notional` も未約定引当も足さない（足すと二重計上になる）。
        `cash_balance` が渡されない/0 のときは従来どおり投資済み額を分母にする
        （余力を取得できなかった場合に、より厳しい側で判定するフォールバック）。
        """
        max_ratio = self._conf.get("max_sector_ratio", 0.40)
        if snapshot is not None:
            all_pos = snapshot.positions
        else:
            with get_session() as session:
                all_pos = session.scalars(select(Position).where(Position.quantity > 0)).all()
        # 未約定BUYの引当も「買った後の集中度」として加味する（発注前に上限超過を防ぐ）
        reserved_total, reserved_by_sector = self._reserved_buy_by_sector(snapshot)
        if not all_pos and reserved_total <= 0 and candidate_notional <= 0:
            return True, ""
        closes = snapshot.closes if snapshot is not None else latest_closes([p.symbol for p in all_pos])
        positions_value = 0.0
        same_sector_value = reserved_by_sector.get(sector, 0.0) + candidate_notional
        for p in all_pos:
            price = closes.get(p.symbol) or p.avg_cost
            value = p.quantity * price
            positions_value += value
            if p.sector == sector:
                same_sector_value += value
        if cash_balance > 0:
            total_value = cash_balance + positions_value
        else:
            total_value = positions_value + reserved_total + candidate_notional
        if total_value <= 0:
            return True, ""
        ratio = same_sector_value / total_value
        if ratio >= max_ratio:
            return False, (
                f"セクター集中率が上限({max_ratio:.0%})超: {sector} "
                f"（{same_sector_value:,.0f}円 / 総資金{total_value:,.0f}円 = {ratio:.0%}）"
            )
        return True, ""

    def evaluate_exit(self, symbol: str, current_price: float) -> tuple[bool, str]:
        """損切り・ブレークイーブン・トレーリングストップを統合した退出判定。

        呼び出しのたびに保有開始以降の最高値(Position.peak_price)を観測値で更新・永続化する
        （5分間隔のstop_loss_check等から呼ばれる前提。市場時間中ずっと監視するのはこの値のため）。

        ロジック:
          1. 基準ライン = avg_cost × (1 + stop_loss_pct)（従来の損切りラインそのまま）
          2. ピーク時の含み益率が breakeven_trigger_pct 以上に達したら、基準ラインを
             avg_cost（ブレークイーブン）まで引き上げる（一度上がった分、元本割れの
             リスクを取らない）。
          3. 同時にトレーリングストップ（ピーク × (1 - trailing_stop_pct)）も有効化し、
             基準ラインと比べて高い方（より安全な方）を採用する（ピークが伸びるほど
             ラインも追随して上がる）。
          breakeven_trigger_pct / trailing_stop_pct が0（未設定）ならこの2機能は無効になり、
          従来の損切りのみの挙動と完全に一致する。

        戻り値: (退出すべきか, 理由)。理由は "stop_loss"（基準ライン到達） /
        "trailing_stop"（ブレークイーブン/トレーリングで保全した利益の確定）。
        """
        stop_pct = self._conf.get("stop_loss_pct", -0.05)
        trailing_pct = self._conf.get("trailing_stop_pct", 0.0)
        breakeven_trigger_pct = self._conf.get("breakeven_trigger_pct", 0.0)

        with get_session() as session:
            pos = session.scalar(select(Position).where(Position.symbol == symbol))
            if pos is None or pos.avg_cost <= 0:
                return False, ""
            avg_cost = pos.avg_cost
            new_peak = max(pos.peak_price or avg_cost, current_price)
            if new_peak != pos.peak_price:
                pos.peak_price = new_peak
                session.commit()
            peak = new_peak

        effective_stop_price = avg_cost * (1 + stop_pct)
        peak_gain_pct = (peak - avg_cost) / avg_cost
        armed = breakeven_trigger_pct > 0 and peak_gain_pct >= breakeven_trigger_pct
        if armed:
            effective_stop_price = max(effective_stop_price, avg_cost)
            if trailing_pct > 0:
                effective_stop_price = max(effective_stop_price, peak * (1 - trailing_pct))

        # data/stop_loss.pause がある間は損切りと保有期限の売りをしない（2026-11-10 ユーザー指示）。
        # 建値ストップ・トレーリング（armed）も、取得単価を下回るなら売らない（2026-11-19 ユーザー指示）。
        # 成行は判定値より下で約定しうるので余裕を見る（2026-12-09: 9434 が取得単価ちょうどで発動し、
        # 1刻み下の 243.4円で約定して -20円）
        paused = STOP_LOSS_PAUSE.exists()
        blocked = paused and (not armed or current_price < avg_cost * (1 + PAUSE_EXIT_MARGIN))
        if current_price <= effective_stop_price and not blocked:
            pnl_pct = (current_price - avg_cost) / avg_cost
            reason = "trailing_stop" if armed else "stop_loss"
            label = "トレーリングストップ/ブレークイーブン到達" if armed else "損切りライン到達"
            logger.warning(f"{label}: {symbol} 損益率={pnl_pct:.2%} ピーク以降の最高値={peak:.0f}")
            return True, reason
        if not paused and self._is_stale(symbol, avg_cost, current_price):
            return True, "time_stop"
        return False, ""

    def _is_stale(self, symbol: str, avg_cost: float, current_price: float) -> bool:
        """保有期限（time_stop）: time_stop_days 以上保有して含み益率が
        time_stop_min_gain_pct 未満なら、動かない銘柄として退出対象にする。

        損失側も含める（「戻るまで待つ」で資金を寝かせない）。保有開始は残ロットのうち
        最古のBUY約定日。Position.opened_at は旧実装で再エントリー時に更新されず
        古いまま残っている行があるため使わない。time_stop_days が0なら無効。
        """
        days = self._conf.get("time_stop_days", 0)
        if days <= 0:
            return False
        gain = (current_price - avg_cost) / avg_cost
        if gain >= self._conf.get("time_stop_min_gain_pct", 0.0):
            return False
        with get_session() as session:
            start = session.scalar(select(func.min(Fill.filled_at)).where(
                Fill.symbol == symbol, Fill.side == "BUY", Fill.remaining_qty > 0))
        if start is None or (clock.now() - start).days < days:
            return False
        logger.warning(f"保有期限到達: {symbol} 保有開始={start:%Y-%m-%d} 損益率={gain:.2%}")
        return True

    def partial_take_qty(self, symbol: str, current_price: float) -> int:
        """一部利確で売る株数（0なら売らない）。

        含み益率が partial_take_profit_pct 以上で、今の保有サイクルでまだ一部利確して
        いなければ、保有の partial_take_profit_ratio を単元単位で切り捨てた株数。
        100株しか持っていない銘柄は分割できないので0（トレーリングストップに任せる）。
        """
        pct = self._conf.get("partial_take_profit_pct", 0.0)
        if pct <= 0:
            return 0
        with get_session() as session:
            pos = session.scalar(select(Position).where(Position.symbol == symbol))
            if pos is None or pos.avg_cost <= 0 or pos.quantity <= 0 or pos.partial_taken:
                return 0
            if (current_price - pos.avg_cost) / pos.avg_cost < pct:
                return 0
            ratio = self._conf.get("partial_take_profit_ratio", 0.5)
            return int(pos.quantity * ratio) // LOT_SIZE * LOT_SIZE

    def mark_partial_taken(self, symbol: str) -> None:
        """一部利確の注文が通ったことを記録する（同じサイクルで繰り返さない）。"""
        with get_session() as session:
            pos = session.scalar(select(Position).where(Position.symbol == symbol))
            if pos is not None:
                pos.partial_taken = True
                session.commit()

    def validate_buy(self, symbol: str, price: float,
                     cash_balance: float, sector: Optional[str] = None) -> tuple[bool, str]:
        """買い注文の総合バリデーション。

        判定開始時に一括スナップショットを取り、各チェックへ渡す（DB往復削減・
        判定中の口座状態の揺れを防ぐバッチ整合。P2-6）。
        """
        snap = self.build_snapshot()
        ok, reason = self.can_place_order(snap)
        if not ok:
            return False, reason
        ok, reason = self.check_max_positions(candidate_symbol=symbol, snapshot=snap)
        if not ok:
            return False, reason
        quantity = self.calc_position_size(symbol, price, cash_balance, snapshot=snap)
        if quantity <= 0:
            return False, self._explain_zero_size(symbol, price, cash_balance, snap)
        if sector:
            # この注文自体の金額もセクター集中度に加味する（発注前に超過を弾く。再レビュー P1-2）
            ok, reason = self.check_sector_concentration(
                sector, candidate_notional=price * quantity, snapshot=snap,
                cash_balance=cash_balance)
            if not ok:
                return False, reason
        return True, ""
