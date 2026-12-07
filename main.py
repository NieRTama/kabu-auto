"""
kabu-auto メインエントリポイント
起動: python main.py
ダッシュボード: http://localhost:8080

このファイルは依存を結線してスケジューラにジョブを登録するだけの薄い composition root。
データ更新・ML再学習・損切り監視・シグナルスキャン・朝の発注の各ロジックは
src/services/trading.py の TradingServices に切り出している。
"""
import atexit
import json
import os
import sys
import threading
import time
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from loguru import logger

from src.core import (
    config as cfg, logger as log_setup, watchlist as watchlist_store,
    risk_profile as risk_profile_store, halt as halt_store, trading_mode as tm,
    process_lock, reference_capital as reference_capital_store, broker_wait, broker_auth,
    discord_bot, broker_launcher, broker_full_login, broker_watch, code_version, discord_queries, ops_summary,
    discord_slash, gmail_token, gmail_remote_auth,
    market_calendar, clock, session_watch,
)
from src.core import alerts as alerts_mod
from src.core.alerts import alert
from src.core.netutil import is_port_available, serve_in_selector_loop
from src.core.scheduler import TradingScheduler
from src.api.kabu_client import KabuClient
from src.data import database as db
from src.execution.order_manager import OrderManager
from src.risk.manager import RiskManager
from src.strategy import ml_model
from src.services.trading import TradingServices, _select_latest_signals  # noqa: F401  (テスト互換のため再エクスポート)
from src.dashboard.app import (
    app as dashboard_app, set_order_manager, set_ml_retrain_fn, set_data_update_fn, set_signal_scan_fn,
    set_kabu_client, update_status, _get_lan_ip, get_emergency_token,
)


def main() -> None:
    load_dotenv()  # .env の KABU_API_PASSWORD などを読み込む（任意・存在しなければ無視）
    cfg.load("config.yaml")
    watchlist_store.load("watchlists.json")  # 旧 watchlist.json があれば自動移行される
    risk_profile_store.load("risk_profile.json")  # アクティブなリスクプロファイルを config に適用
    reference_capital_store.load("reference_capital.json")  # X日次レポートの%算出用基準資金
    halt_store.load("data/trading_halt.json")  # 取引停止スイッチの状態を復元（停止中なら起動後も維持）
    log_setup.setup()
    # 稼働中のコードを記録（起動後にコード・設定が更新されたら定期報告で知らせる）
    code_version.capture()
    logger.info(f"稼働コード: {code_version.describe()}")
    db.init()

    trading_conf = cfg.get_section("trading")
    dash_conf = cfg.get_section("dashboard")
    mode = trading_conf.get("mode", "paper")

    # ─── モード妥当性チェック ──────────────────────────────────
    if not tm.is_valid(mode):
        logger.critical(
            f"不正な trading.mode です: {mode!r}。"
            f"次のいずれかを指定してください: {', '.join(tm.VALID_MODES)}"
        )
        sys.exit(1)
    logger.info(f"取引モード: {tm.description(mode)}")

    # ─── 多重起動防止（再レビュー P1-1）────────────────────────
    # 同一PCでの誤った二重起動はスケジューラジョブの重複実行・二重発注・WebSocket
    # 接続競合・DB破壊につながるため、実発注の可能性があるモードでは起動を中断する。
    # paper はDB/ログ/バックテスト結果の汚染リスクはあるが実資金リスクは無いため、
    # config の runtime.allow_multiple_paper_instances=true のときのみ警告のみで続行する
    # （既定 false = paper でも多重起動は中断。テストデータ整合性を優先した安全側の既定）。
    allow_multi_paper = cfg.get_section("runtime").get("allow_multiple_paper_instances", False)
    lock_ok, lock_detail = process_lock.acquire("data/kabu_auto.lock")
    if lock_ok:
        # 正常取得時のみ解放を atexit に登録する。sys.exit(1) や予期せぬ例外で
        # 起動が中断されてもロックファイルが残らないようにする（KeyboardInterrupt
        # だけでなくあらゆる正常終了経路をカバー）。release() は自分が書いたロックの
        # ときのみ削除するため、多重呼び出し・他プロセスのロック残存に対して安全。
        atexit.register(process_lock.release)
    else:
        if mode == "paper" and allow_multi_paper:
            logger.warning(
                f"多重起動を検知しましたが paper モード（allow_multiple_paper_instances=true）"
                f"のため続行します: {lock_detail}"
            )
        else:
            logger.critical(
                f"多重起動を検知したため起動を中断します: {lock_detail}。"
                "別の kabu-auto プロセスを終了してから再起動してください"
                + ("（paper でも多重起動を許可するには config の "
                   "runtime.allow_multiple_paper_instances を true にしてください）"
                   if mode == "paper" else "")
            )
            sys.exit(1)

    # ─── 実発注モード（live / semi_live）の起動確認 ─────────────
    # 実際の資金で発注しうるモードは二重確認を要求する（dry_run は読み取りのみなので不要）。
    if tm.places_real_orders(mode):
        if os.environ.get("CONFIRM_LIVE_TRADING", "").lower() != "true":
            logger.error(
                f"{tm.description(mode)}を起動するには環境変数 CONFIRM_LIVE_TRADING=true が必要です。"
                "  例: CONFIRM_LIVE_TRADING=true python main.py"
            )
            sys.exit(1)
        logger.warning(f"【{tm.description(mode)}】実際の資金を使用して取引します。")

    client = KabuClient()
    set_kabu_client(client)  # ダッシュボードの銘柄名自動入力（日本語優先）用

    def _live_prices(symbols: list) -> dict:
        """保有銘柄の現在値をブローカーの板からまとめて取得する（含み損益用）。

        2026-09-09: RiskManager が含み損益・ドローダウンをOHLCV終値だけで計算しており、
        実際は+7,100円の含み益があるのに-440円の含み損と表示される事故があった
        （yfinanceの`end`引数が排他的なため、日次データ更新でも「前営業日」までしか
        入らない）。既にAPI接続しているブローカーの板を使う。1銘柄の取得失敗が
        他銘柄を巻き込まないよう、失敗はログに残して読み飛ばす
        （呼び出し元のRiskManager.get_current_prices()がOHLCV終値へフォールバックする）。
        """
        prices = {}
        # 休場日（土曜9:00の週次レポート等）や未ログイン中は板が401を返すだけなので叩かない
        if market_calendar.is_holiday(clock.today()) or broker_auth.is_expired():
            return prices
        for sym in symbols:
            try:
                board = client.get_board(sym)
                price = board.get("CurrentPrice") or 0
                if price:
                    prices[sym] = float(price)
            except Exception as e:
                logger.warning(f"含み損益用の現在値取得に失敗（終値で代用します）: {sym} {e}")
        return prices

    # paper はkabuステーションが起動していなくても動く設計（yfinance完結）のため、
    # ここで板を叩かない。live/dry_run/semi_liveは既にAPI接続済みなので使う。
    risk = RiskManager(price_fn=None if tm.is_paper(mode) else _live_prices)
    risk.restore_daily_state()  # 再起動しても当日の損失上限・注文数カウンタを引き継ぐ
    order_mgr = OrderManager(client, risk)
    scheduler = TradingScheduler()

    set_order_manager(order_mgr)

    # 起動時のログイン待ちから呼ぶため、待機より前に定義する（後ろだと NameError）
    def _full_login_broker(*, manual: bool = False) -> tuple[bool, str]:
        """kabuステーションの起動〜ログイン〜2段階認証入力までを完全自動化する
        （設定を読んで broker_full_login へ委譲）。

        manual=True は人が明示的に頼んだ実行（Discord の full_login）。
        broker_launcher.launch() の manual と同じ考え方で、日次上限では止めない。
        """
        rt = cfg.get_section("runtime")
        return broker_full_login.run(
            manual=manual,
            max_attempts_per_day=int(
                rt.get("broker_full_login_max_attempts_per_day",
                       broker_full_login.DEFAULT_MAX_ATTEMPTS_PER_DAY)
            ),
            timeout_seconds=int(
                rt.get("broker_full_login_timeout_seconds",
                       broker_full_login.DEFAULT_TIMEOUT_SECONDS)
            ),
        )

    def _startup_full_login() -> None:
        """起動時のログイン待ちに入ったら、完全自動ログインを1回試す（2026-10-14）。

        起動時はKabuSにつながるまで待ってからスケジューラを起動する一方、完全自動
        ログインはスケジューラのジョブからしか呼ばれていなかった。そのため平日にPCを
        再起動すると「つながるまでスケジューラが起動せず、スケジューラが無いので
        ログインされない」行き詰まりで、人が手動でログインするまで止まっていた。
        失敗しても従来どおり手動ログインを待ち続ける（今より悪くならない）。
        """
        if not bool(cfg.get_section("runtime").get("broker_full_login_enabled", False)):
            return
        ok, detail = _full_login_broker()
        if ok:
            alert("kabuステーションの完全自動ログインを実行しました（起動時）", detail,
                  level=alerts_mod.LEVEL_INFO)
        else:
            alert("kabuステーションの完全自動ログインに失敗しました（起動時）",
                  f"{detail}\n手動でログインしてください。")

    # ─── 初回トークン取得（kabuステーションのログイン待ちを含む）──────
    # OS起動時に自動実行すると kabuステーションがまだ起動・ログインされておらず
    # 必ず接続に失敗する。ログイン自体は2段階認証があり人手が要るため、
    # 「ログインされるまで静かに待つ」ことで自動起動を成立させる（0で従来動作）。
    # 0 = 無制限に待つ（既定）。時間制限を設けると「その時間内にログインしないと
    # 起動しない」ことになり、朝寝坊や通知の見落としで丸一日動かなくなる。
    wait_minutes = float(cfg.get_section("runtime").get("wait_for_broker_minutes", 0) or 0)
    wait_unlimited = wait_minutes <= 0
    limit_text = "接続できるまで待機します" if wait_unlimited else f"最大{wait_minutes:.0f}分待機します"
    # 休場日は待たない。土日祝は kabuステーションにログインしていないのが普通で、
    # 無制限に待つとスケジューラが起動せず db_backup 等の日次ジョブまで止まる。
    # さらに「ログイン待ち」の🔴が届き、対応不要な通知で🔴の価値が下がる
    # （2026-09-05 土曜に実際に発生。取引が無い日に接続を必須にする理由が無い）。
    is_closed_today = market_calendar.is_holiday(clock.today())

    def _launch_limit() -> int:
        return int(cfg.get_section("runtime").get(
            "max_launch_attempts_per_day", broker_launcher.DEFAULT_MAX_ATTEMPTS_PER_DAY))

    def _restart_broker() -> tuple[bool, str]:
        return broker_launcher.restart(
            cfg.get_section("runtime").get("broker_exe_path", "") or "",
            max_attempts_per_day=_launch_limit(),
        )

    def _restart_paused() -> bool:
        return os.path.exists(os.path.join("data", "broker_restart.pause"))

    wait_watcher = broker_watch.StartupWaitWatcher(monotonic=time.monotonic())
    if is_closed_today:
        logger.info(
            "休場日のためkabuステーションのログイン待ちを省略します"
            f"（{market_calendar.holiday_name(clock.today())}）"
        )
        try:
            client.refresh_token()
            connected = True
        except Exception as e:
            connected = False
            logger.info(f"休場日: kabuステーションへ接続できませんが起動を続行します: {e}")
    else:
        def _on_startup_wait() -> None:
            alert(
                "kabuステーションのログイン待ち",
                f"{tm.description(mode)}で起動しましたが、kabuステーションへ接続できません。"
                f"kabuステーションを起動してログインしてください（{limit_text}）。",
            )
            _startup_full_login()

        connected = broker_wait.wait_for_broker(
            client.refresh_token,
            timeout_seconds=wait_minutes * 60,
            unlimited=wait_unlimited,
            on_wait_start=_on_startup_wait,
            on_tick=lambda: wait_watcher.tick(
                now=clock.now(), monotonic=time.monotonic(), runtime=cfg.get_section("runtime"),
                refresh_token=client.refresh_token, restart=_restart_broker,
                launch=lambda: broker_launcher.launch(
                    cfg.get_section("runtime").get("broker_exe_path", "") or "",
                    max_attempts_per_day=_launch_limit()),
                alert=alert, pause_exists=_restart_paused,
            ),
            on_connected=lambda waited: alert(
                "kabuステーションへ接続しました",
                f"{waited / 60:.1f}分の待機後に接続し、{tm.description(mode)}で稼働を開始します。",
            ),
        )
    if connected:
        broker_auth.mark_valid()
    else:
        # 接続できないまま続行する場合（paper/dry_run）も認証切れとして記録し、
        # ダッシュボード・発注ゲートが実態を反映するようにする。
        broker_auth.mark_expired("起動時にkabuステーションへ接続できませんでした")
        # 実発注モード（live / semi_live）でAPI接続できないまま起動を続けると、口座状態を
        # 把握できないまま発注ロジックだけが動く危険な状態になる（fail-closed）。
        # ただし休場日は発注機会そのものが無いため中断しない。認証は expired のままなので
        # 発注ゲートは閉じたままで、翌営業日の token_refresh / auth_recovery_check が
        # 回復させる。ここで中断すると休場日に一切起動できなくなる。
        if tm.places_real_orders(mode) and not is_closed_today:
            logger.critical(
                f"{tm.description(mode)}でkabuステーション接続に失敗。起動を中断します。"
            )
            sys.exit(1)
        logger.warning(f"kabuステーション接続失敗（{tm.description(mode)}で継続）")

    # ─── 起動時注文同期（ライブモードのみ）────────────────
    order_mgr.sync_on_startup()

    # ─── プリフライトチェック（paper 以外）────────────────
    # 実発注モードは致命的失敗があれば起動中断（fail-closed）。dry_run は記録のみ。
    if mode != "paper":
        from src.core import preflight
        result = preflight.run_preflight(
            client, mode,
            base_url=cfg.get_section("kabu_station").get("base_url", ""),
            dash_host=dash_conf.get("host", "127.0.0.1"),
            dash_port=dash_conf.get("port", 8080),
            # 休場日は未ログインが通常なので疎通は見ない（設定ミスの検査は続ける）
            skip_api=is_closed_today,
            runtime=cfg.get_section("runtime"),
        )
        preflight.log_results(result)
        if not result["ok"] and tm.places_real_orders(mode):
            logger.critical(
                f"{tm.description(mode)}のプリフライトチェックに失敗しました。起動を中断します。"
            )
            sys.exit(1)

    # ─── MLモデルロード ────────────────────────────────────
    model = ml_model.load()
    if model is None:
        logger.info("学習済みモデルなし。十分なデータが揃い次第 /retrain を実行してください。")

    # ─── 取引サービス（スケジューラジョブの実体）────────────
    # ウォッチリストは各ジョブ内で watchlist_store から毎回最新を取得するため、
    # GUIでの追加・削除がプロセス再起動なしで次回実行から反映される。
    services = TradingServices(client, risk, order_mgr, model)

    # ─── インフラ系の小ジョブ（composition root に置く）──────
    def _launch_broker(*, manual: bool = False) -> tuple[bool, str]:
        """kabuステーションを起動する（設定を読んで launcher へ委譲）。

        manual=True は人が明示的に頼んだ起動（Discord の launch）。日次上限は
        「自動起動の暴走」を止めるためのものなので、人の操作までは縛らない
        （自動起動を無効にした構成では、これが唯一の起動経路になる）。
        誤操作による二重起動は launcher 側のクールダウンが防ぐ。
        """
        rt = cfg.get_section("runtime")
        return broker_launcher.launch(
            rt.get("broker_exe_path", "") or "",
            max_attempts_per_day=int(
                rt.get("max_launch_attempts_per_day",
                       broker_launcher.DEFAULT_MAX_ATTEMPTS_PER_DAY)
            ),
            manual=manual,
        )

    def broker_daily_restart_job():
        """平日08:25: 前日から起動したままの KabuS を起動し直し、人はログインだけにする。"""
        broker_watch.run_daily_restart(
            runtime=cfg.get_section("runtime"), refresh_token=client.refresh_token,
            restart=_restart_broker, alert=alert,
            closed_today=market_calendar.is_holiday(clock.today()),
            pause_exists=_restart_paused,
        )

    def login_reminder_job():
        broker_watch.login_reminder_tick(now=clock.now(), expired=broker_auth.is_expired(), alert=alert)

    def broker_full_login_job():
        """スケジューラから呼ばれる完全自動ログインジョブ（平日08:30）。

        broker_full_login_enabled が false の間は何もしない（段階導入のフラグ）。
        休場日は認証が切れていても異常ではないため実行しない
        （token_refreshと同じ二重ガードの型。2026-09-05に休場日誤発報の実例あり）。
        """
        rt = cfg.get_section("runtime")
        if not bool(rt.get("broker_full_login_enabled", False)):
            return
        if market_calendar.is_holiday(clock.today()):
            logger.info(
                f"完全自動ログイン省略: 本日は休場です（{market_calendar.holiday_name(clock.today())}）"
            )
            return
        # KabuSを強制終了する前の最終確認。人が08:30より前にログイン済みなら
        # トークンが取れるので、止めて再ログインする必要はない（2026-10-13の再発防止）。
        if broker_watch.auth_valid_now(client.refresh_token):
            logger.info("完全自動ログイン省略: 認証は有効です（トークンを取得できました）")
            return
        ok, detail = _full_login_broker()
        if ok:
            alert(
                "kabuステーションの完全自動ログインを実行しました",
                detail,
                level=alerts_mod.LEVEL_INFO,
            )
        else:
            alert(
                "kabuステーションの完全自動ログインに失敗しました",
                f"{detail}\n手動でログインしてください。",
            )

    def session_check_job():
        """スケジューラから呼ばれる画面セッション監視ジョブ（平日08:20）。

        broker_full_login_enabled が false の間はGUI自動化を使わないため確認不要。
        休場日はログイン自体が不要なため実行しない（他ジョブと同じ二重ガードの型）。
        何も異常が無ければ通知しない（token_refreshの休場スキップと同じ思想で、
        平常時に🟢が毎日届くと本物の異常を見落とす）。
        """
        rt = cfg.get_section("runtime")
        if not bool(rt.get("broker_full_login_enabled", False)):
            return
        if market_calendar.is_holiday(clock.today()):
            return
        session_id = session_watch.is_console_disconnected()
        if session_id is None:
            return
        ok, detail = session_watch.reconnect_to_console(session_id)
        if ok:
            alert(
                "画面セッションを自動復帰しました",
                "深夜のリモートデスクトップ切断後、画面セッションが切断されたままでした。"
                f"自動的に復帰させました。詳細: {detail}",
                level=alerts_mod.LEVEL_INFO,
            )
        else:
            alert(
                "画面セッションの自動復帰に失敗しました",
                f"{detail}\n"
                "このままでは8:30の完全自動ログインがGUIを操作できず失敗する見込みです。"
                "8:30までにリモートデスクトップ等でサインインし直すか、"
                "コンソールへ直接ログインしてください。",
            )

    def gmail_token_check_job():
        if not bool(cfg.get_section("runtime").get("broker_full_login_enabled", False)):
            return
        found = gmail_token.reminder(clock.now())
        if found:
            level, message = found
            alert("Gmail認証の再実施が必要です", message, level=level)

    def token_refresh():
        """毎朝のトークン更新。失敗＝ログイン認証切れとみなし、再ログインを待って復帰する。

        kabuステーションの認証はPCを起動したままでも日をまたぐと切れるため、
        毎朝ここで401になるのが通常運転（2026-08-26/27 は失敗後リトライが無く、
        終日401のまま「発注可」を表示し続ける抜け殻状態になっていた）。
        失敗したら発注を止めたうえで通知し、ログインされ次第そのまま自動復帰する。
        """
        # 休場日は取引が無く、認証が切れていても異常ではない。ここで通知すると
        # 「対応不要な🔴」が毎週末に届き、本物の🔴を無視する癖がつく
        # （2026-09-05 土曜に実際に発報した）。cron の mon-fri と二重で守る。
        if market_calendar.is_holiday(clock.today()):
            logger.info(
                f"トークン更新省略: 本日は休場です（{market_calendar.holiday_name(clock.today())}）"
            )
            return
        try:
            client.refresh_token()
            broker_auth.mark_valid()
        except Exception as e:
            broker_auth.mark_expired(str(e))
            # アプリの生死で案内を変える。「新しく起動しないでください」と無条件に
            # 言うと、本当にクラッシュしたとき（2026-08-31）に「何もするな」と
            # 伝えることになり、終日取引が止まる。
            # is_running() ではなく probe_running() を使う（確認できなかったことを
            # 「起動中」と混同しない。前者は起動判断用に安全側へ倒している）。
            alive = broker_launcher.probe_running()
            if alive is True:
                guidance = (
                    "kabuステーションは起動したまま認証だけが日次で切れます。"
                    "アプリは起動しているので、新しく起動せず（二重起動になります）、"
                    "開いている窓でログインしてください。"
                )
            elif alive is False:
                guidance = (
                    "kabuステーション自体が起動していません。"
                    "アプリを起動してログインしてください。"
                )
            else:
                guidance = (
                    "アプリが起動しているかは確認できませんでした。"
                    "窓が開いていればそこでログインし（二重起動を避けるため"
                    "新しく起動しない）、開いていなければ起動してください。"
                )
            alert(
                "kabuステーションの再ログインが必要です",
                "APIトークン更新に失敗しました（ログイン認証切れ）。\n"
                f"{guidance}\n"
                "ログインが済み次第、自動で取引を再開します"
                f"（時間制限なく待ち続けます）。詳細: {e}",
            )

    # プロセス断を知らせるかどうかの判断は broker_watch に置いてある
    # （休場日・判定不能・再通知間隔・自動起動の有無の分岐をテストできるようにするため）。
    broker_down = broker_watch.BrokerDownNotifier()

    def auth_recovery_check():
        """認証切れの間、定期的に再接続を試みて自動復帰する。

        以前は token_refresh 内で30分だけブロッキング待機していたが、
        タイムアウトすると翌朝まで復帰しない穴があった（2026-08-29 に発生。
        朝寝坊や通知の見落としで丸一日の取引機会を失う）。時間制限を撤廃し、
        認証が戻るまで何度でも試し続ける方式に変えた。
        """
        def _on_recovered():
            alert(
                "kabuステーションの認証が回復しました",
                "再ログインを検知しました。取引を再開します。",
                level=alerts_mod.LEVEL_INFO,
            )
            # 朝のログインが遅れて 9:05 の発注を逃した場合に備え、
            # 場中かつ締切前なら逃した分をその場で取り返す
            # （2026-08-31 は10:58復帰で朝の発注機会を失い当日の約定が0件だった）。
            services.catchup_execution()

        # 本体は broker_watch.recovery_tick（1日の時系列で回すテストを書けるよう
        # 依存を引数で渡す。tests/test_recovery_scenario.py 参照）。
        broker_watch.recovery_tick(
            refresh_token=client.refresh_token,
            on_recovered=_on_recovered,
            probe_running=broker_launcher.probe_running,
            now=clock.now(),
            runtime=cfg.get_section("runtime"),
            launch_broker=_launch_broker,
            full_login=_full_login_broker,
            notifier=broker_down,
            alert=alert,
            monotonic=time.monotonic(),
        )

    def db_backup():
        try:
            db.backup()
        except Exception as e:
            logger.error(f"バックアップ失敗: {e}")

    set_ml_retrain_fn(services.ml_retrain)
    set_data_update_fn(services.data_update)
    set_signal_scan_fn(services.signal_scan)

    # ─── Discordリモコン（任意。未設定なら無効）──────────────
    # 外出先からの状態確認・緊急停止用。秘密情報は運ばせない方針のため、
    # .env の書き込みや認証情報の送受信、緊急全決済は実装しない
    # （全決済は誤爆時の損害が大きいのでダッシュボードのトークン必須経路に限定）。
    def _cmd_status(_args: str) -> str:
        snap = order_mgr.status_snapshot()
        auth = "有効" if not broker_auth.is_expired() else "切れ（要ログイン）"
        order_state = "可" if snap["can_place_order"] else f"不可（{snap['block_reason']}）"
        msg = (f"モード: {tm.description(mode)}\n"
               f"発注: {order_state}\n"
               f"kabuステーション認証: {auth}\n"
               f"未解決注文: {snap['unresolved_orders']}件 / "
               f"承認待ち: {snap['pending_approvals']}件\n"
               f"稼働コード: {code_version.describe()}")
        stale = code_version.stale_notice()
        return f"{msg}\n{stale}" if stale else msg

    def _reference_capital() -> float:
        """損益率の算出基準（日次レポートと同じ基準を使い、数字を食い違わせない）。"""
        from src.core import reference_capital as ref_capital_store
        paper_base = float(trading_conf.get("paper_initial_capital", 500_000))
        return ref_capital_store.percent_basis(mode, paper_initial_capital=paper_base)

    def _cmd_summary(_args: str) -> str:
        """本日の運用概要。総資産は本体プロセス内で計算する（口座余力を取れるのは本体だけ）。"""
        from src.core import total_assets
        try:
            assets = total_assets.compute(
                mode, client=client, price_fn=risk.get_current_prices,
                paper_base=float(trading_conf.get("paper_initial_capital", 500_000)),
                basis=_reference_capital())
        except Exception as e:
            logger.warning(f"summary: 総資産の算出に失敗しました: {e}")
            assets = {"total": None, "cash_error": str(e)[:200]}
        return ops_summary.build(clock.today(), full=False, assets=assets)

    def _cmd_positions(_args: str) -> str:
        return discord_queries.format_positions(_reference_capital())

    def _cmd_today(_args: str) -> str:
        return discord_queries.format_today_trades()

    def _cmd_pnl(_args: str) -> str:
        return discord_queries.format_pnl(_reference_capital())

    def _cmd_orders(_args: str) -> str:
        return discord_queries.format_open_orders()

    def _cmd_launch(_args: str) -> str:
        """kabuステーションを起動する（認証は認証アプリで人が行う）。"""
        ok, detail = _launch_broker(manual=True)
        if ok:
            return f"{detail}\n認証アプリで承認してください。承認後は自動で取引を再開します"
        return detail

    def _cmd_full_login(_args: str) -> str:
        """kabuステーションの起動〜ログイン〜2段階認証入力まで完全自動で行う。"""
        ok, detail = _full_login_broker(manual=True)
        if ok:
            return f"{detail}\n接続確認まで数分かかることがあります"
        return detail

    def _cmd_reconnect(_args: str) -> str:
        """ログイン直後に「今すぐ繋いで」と指示するためのコマンド。

        定期チェック（5分間隔）でも復帰するが、外出先からログインした直後に
        待たずに反映させたい場合に使う。
        """
        if not broker_auth.is_expired():
            return "認証は有効です（再接続は不要）"
        try:
            client.refresh_token()
        except Exception as e:
            return f"再接続に失敗しました。kabuステーションにログインしてから再度お試しください: {e}"
        broker_auth.mark_valid()
        return "再接続しました。取引を再開します"

    def _cmd_gmail_auth(args: str) -> str:
        """Gmail認証をDiscord経由（スマホ）でやり直す。

        引数なし: 認証URLを発行する。引数あり: 許可後にリダイレクトされた
        （スマホでは開けない）URLを貼り付けてトークン交換を完了する。
        """
        text = args.strip()
        if text:
            return gmail_remote_auth.finish(text)
        return gmail_remote_auth.start()

    def _cmd_halt(args: str) -> str:
        halt_store.engage(args.strip() or "Discordから手動停止")
        return "取引を停止しました（新規発注を抑止。損切り・緊急決済は引き続き動作します）"

    def _cmd_resume(_args: str) -> str:
        halt_store.release()
        return "取引を再開しました"

    discord_conf = cfg.get_section("alerts")
    _bot_token = (os.environ.get("DISCORD_BOT_TOKEN", "")
                  or discord_conf.get("discord_bot_token", ""))
    _bot_channel = (os.environ.get("DISCORD_BOT_CHANNEL_ID", "")
                    or str(discord_conf.get("discord_bot_channel_id", "")))
    _bot_users = {os.environ.get("DISCORD_ALLOWED_USER_ID", "")}
    # (関数, 説明)。説明は help とスラッシュコマンドの候補表示に使う。
    # メンション方式とスラッシュ方式で**同じ定義を共有**する（実装を二重に持たない）。
    _discord_handlers = {
        "status": (_cmd_status, "稼働状況（モード・発注可否・認証・未解決注文）"),
        "positions": (_cmd_positions, "保有建玉（取得単価・現在値・含み損益）"),
        "today": (_cmd_today, "本日の約定履歴と確定損益"),
        "summary": (_cmd_summary, "本日の運用概要（総資産・損益・エラー件数・ALERT一覧）"),
        "pnl": (_cmd_pnl, "損益サマリ（当日/週次/月次/総合）"),
        "orders": (_cmd_orders, "未約定注文の一覧"),
        "reconnect": (_cmd_reconnect, "認証切れのとき即座に再接続を試みる"),
        "launch": (_cmd_launch, "kabuステーションを起動する（認証は手動）"),
        "full_login": (_cmd_full_login, "kabuステーションの起動〜ログイン〜2段階認証入力まで完全自動化する"),
        "gmail_auth": (_cmd_gmail_auth, "Gmail認証をやり直す（引数なし→URL発行／許可後のURLを付けて再実行→完了）"),
        "halt": (_cmd_halt, "取引を停止する（例: halt 様子見。退出は継続）"),
        "resume": (_cmd_resume, "取引を再開する"),
    }
    # メンション方式（30秒ポーリング）。Gateway が切れていても操作できる経路として残す。
    remote = discord_bot.build(
        token=_bot_token, channel_id=_bot_channel,
        allowed_user_ids=_bot_users, handlers=_discord_handlers,
    )
    # スラッシュコマンド（Gateway 常時接続・即時応答）。discord.py 未導入なら無効。
    slash = discord_slash.build(
        token=_bot_token, channel_id=_bot_channel,
        allowed_user_ids=_bot_users, handlers=_discord_handlers,
    )
    if slash is not None:
        atexit.register(slash.stop)

    _emg_token_state_path = Path("data/emergency_token_post_state.json")

    def _emergency_token_post_job():
        """緊急決済トークンを毎朝Discordリモコン用チャンネルへ投稿し、前日分を削除する。

        外出先からダッシュボードの X-Emergency-Token ヘッダーを使うための利便機能。
        Discordチャンネル閲覧者にトークンが見える状態が最大1日分残る点は、
        ユーザー了承済みのトレードオフ（既存のリモコン用チャンネルを再利用）。
        """
        if market_calendar.is_holiday(clock.today()):
            return
        token = get_emergency_token()
        if not token:
            return
        prev_ids = []
        if _emg_token_state_path.exists():
            try:
                state = json.loads(_emg_token_state_path.read_text(encoding="utf-8"))
                prev_ids = state.get("message_ids") or [state.get("message_id")]
            except (json.JSONDecodeError, OSError):
                prev_ids = []
        for prev_id in filter(None, prev_ids):
            try:
                remote.delete(prev_id)
            except Exception as e:
                logger.warning(f"前日分の緊急決済トークン投稿の削除に失敗しました: {e}")
        # トークンは見出しと別のメッセージにする（スマホで長押しコピーしたとき見出しが混ざらないように）
        try:
            new_ids = [
                remote.send(f"🔑 緊急決済トークン（X-Emergency-Token ヘッダー用、{clock.today().isoformat()}時点）"),
                remote.send(token),
            ]
        except Exception as e:
            logger.error(f"緊急決済トークンのDiscord投稿に失敗しました: {e}")
            return
        _emg_token_state_path.write_text(
            json.dumps({"message_ids": new_ids, "date": clock.today().isoformat()}),
            encoding="utf-8",
        )

    # ─── スケジューラのコールバック登録 ──────────────────────
    scheduler.register("broker_full_login", broker_full_login_job)
    scheduler.register("broker_daily_restart", broker_daily_restart_job)
    scheduler.register("login_reminder", login_reminder_job)
    scheduler.register("session_check", session_check_job)
    scheduler.register("gmail_token_check", gmail_token_check_job)
    scheduler.register("risk_reset", risk.reset_daily_counters)
    scheduler.register("token_refresh", token_refresh)
    scheduler.register("data_update", services.data_update)
    scheduler.register("db_backup", db_backup)
    scheduler.register("ml_retrain", services.ml_retrain)
    scheduler.register("stop_loss_check", services.stop_loss_check)
    scheduler.register("signal_scan", services.signal_scan)
    scheduler.register("morning_execution", services.morning_execution)
    scheduler.register("afternoon_execution", services.afternoon_execution)
    scheduler.register("reconcile_orders", services.reconcile_orders)
    scheduler.register("health_check", services.health_check)
    scheduler.register("heartbeat", services.heartbeat)
    scheduler.register("auth_recovery_check", auth_recovery_check)
    scheduler.register("discord_weekly_report", services.post_weekly_summary_to_discord)
    if remote is not None:
        scheduler.register("discord_poll", remote.poll_once)
        scheduler.register("emergency_token_post", _emergency_token_post_job)
    scheduler.register("x_daily_report", services.post_daily_summary_to_x)
    scheduler.register("discord_daily_report", services.post_daily_summary_to_discord)

    # ─── WebSocket 開始 ────────────────────────────────────
    client.start_websocket(on_order_event=order_mgr.on_order_event)

    # ─── スケジューラ起動 ───────────────────────────────────
    scheduler.start()
    update_status(running=True, ws_connected=True, mode=mode)

    # ─── 運用状態バナー（11.1: mode/endpoint/発注可否/LAN公開を起動時に明示）──
    snap = order_mgr.status_snapshot()
    can_order = "可" if snap["can_place_order"] else f"不可（{snap['block_reason']}）"
    lan_exposed = dash_conf.get("host", "127.0.0.1") == "0.0.0.0"
    logger.info(
        "─── 運用状態 ───\n"
        f"  モード      : {tm.description(mode)}\n"
        f"  エンドポイント: {cfg.get_section('kabu_station').get('base_url', '')}\n"
        f"  資金ソース  : {'口座余力(/wallet)' if tm.reads_broker_api(mode) else 'ペーパー初期資金'}\n"
        f"  発注        : {can_order}\n"
        f"  未解決注文  : {snap['unresolved_orders']}件 / 承認待ち: {snap['pending_approvals']}件\n"
        f"  LAN公開     : {'はい(0.0.0.0)' if lan_exposed else 'いいえ(localhost)'}"
    )
    if lan_exposed and tm.places_real_orders(mode):
        logger.warning(
            f"【注意】{tm.description(mode)}でダッシュボードをLAN公開しています。"
            "アクセストークン・ログイン認証が有効であることを確認してください。"
        )
    # dry_run が本番用エンドポイント（検証ポート18081以外）から実際の口座データを
    # 読んでいることを WARNING で明示する（発注はしないが本番口座の実情報を扱っている。
    # プリフライトでも検出するが、運用バナー直後にも目立つ形で出して誤認を防ぐ）。
    base_url = cfg.get_section("kabu_station").get("base_url", "")
    if mode == tm.DRY_RUN and "18081" not in base_url:
        logger.warning(
            f"【注意】dry_run が本番口座データを読み取っています（{base_url}）。"
            "発注は行いませんが、接続先は本番環境です。"
        )

    # ─── ダッシュボード起動（別スレッド）────────────────────
    dash_host = dash_conf.get("host", "127.0.0.1")
    dash_port = dash_conf.get("port", 8080)
    if not is_port_available(dash_host, dash_port):
        msg = f"ダッシュボードのポート {dash_host}:{dash_port} は既に使用中です"
        # 実発注モード（live / semi_live）でダッシュボードが起動できないと、発注ロジックは
        # 動くのに状態の監視・緊急決済操作ができない危険な状態になるため起動を中断する
        if tm.places_real_orders(mode):
            logger.critical(f"{msg}。{tm.description(mode)}のため起動を中断します。")
            sys.exit(1)
        logger.warning(f"{msg}。ダッシュボードが起動できない可能性があります。")

    dash_thread = threading.Thread(
        target=serve_in_selector_loop,
        args=(uvicorn.Server(uvicorn.Config(
            app=dashboard_app, host=dash_host, port=dash_port, log_level="warning",
        )),),
        daemon=True,
    )
    dash_thread.start()
    logger.info(f"ダッシュボード起動: http://localhost:{dash_port}")
    if dash_host == "0.0.0.0":
        logger.info(f"LANからのアクセス: http://{_get_lan_ip()}:{dash_port}")

    # ─── メインループ ────────────────────────────────────────
    logger.info("kabu-auto 起動完了。Ctrl+C で終了。")
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        logger.info("シャットダウン中...")
        scheduler.stop()
        client.stop_websocket()
        update_status(running=False, ws_connected=False, mode=trading_conf.get("mode", "paper"))
        # ロックファイルの解放は atexit.register(process_lock.release) が担う
        # （KeyboardInterrupt 以外の終了経路もカバーするため一元化している）
        logger.info("終了しました")


if __name__ == "__main__":
    main()
