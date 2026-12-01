"""
WebSocket Live Feed Module for Delta Exchange.
Maintains continuous WebSocket connection, subscribes to real-time ticker
(mark price, best bid/ask, funding rate) and candle updates (configurable 5m/4h),
sends periodic heartbeats, tracks staleness/reconnects, and reconnects automatically.
"""

import asyncio
import json
import logging
import threading
import time
from typing import Callable, Optional, Dict, Any
import websockets

logger = logging.getLogger("DeltaWebSocketFeed")


class DeltaWebSocketFeed:
    def __init__(
        self,
        symbol: str = "BTCUSDT",
        ws_url: str = "wss://socket.delta.exchange",
        candle_channel: str = "candlestick_5m",
        on_price_update: Optional[Callable[[float, int], None]] = None,
        on_candle_close: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_ticker_update: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_disconnect: Optional[Callable[[str], None]] = None
    ):
        self.symbol = symbol
        self.ws_url = ws_url
        self.candle_channel = candle_channel
        self.on_price_update = on_price_update
        self.on_candle_close = on_candle_close
        self.on_ticker_update = on_ticker_update
        self.on_disconnect = on_disconnect

        self.is_running = False
        self.thread: Optional[threading.Thread] = None
        self.current_price: Optional[float] = None
        self.latest_ticker: Dict[str, Any] = {}
        self.last_heartbeat_time = 0
        self.last_message_time = 0
        self.reconnect_count = 0
        self.connected = False

    def start(self):
        """Starts WebSocket client in a background daemon thread."""
        if self.is_running:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._run_event_loop, daemon=True)
        self.thread.start()
        logger.info(f"WebSocket client thread started for {self.symbol} ({self.candle_channel}).")

    def stop(self):
        """Stops the WebSocket client."""
        self.is_running = False
        self.connected = False
        logger.info("WebSocket client stop requested.")

    def is_stale(self, max_age_seconds: int = 45) -> bool:
        """Returns True if connected state is False or no message received within max_age_seconds."""
        if not self.connected:
            return True
        if self.last_message_time == 0:
            return True
        return (int(time.time()) - self.last_message_time) > max_age_seconds

    def _run_event_loop(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._connect_and_listen())

    async def _connect_and_listen(self):
        backoff = 1
        while self.is_running:
            try:
                logger.info(f"Connecting to Delta WebSocket at {self.ws_url}...")
                async with websockets.connect(self.ws_url, ping_interval=None) as ws:
                    self.connected = True
                    backoff = 1
                    self.last_message_time = int(time.time())
                    logger.info("Connected to Delta WebSocket.")

                    sub_message = {
                        "type": "subscribe",
                        "payload": {
                            "channels": [
                                {
                                    "name": "v2/ticker",
                                    "symbols": [self.symbol]
                                },
                                {
                                    "name": self.candle_channel,
                                    "symbols": [self.symbol]
                                }
                            ]
                        }
                    }
                    await ws.send(json.dumps(sub_message))
                    logger.info(f"Subscribed to v2/ticker and {self.candle_channel} for {self.symbol}.")

                    heartbeat_task = asyncio.create_task(self._heartbeat(ws))

                    try:
                        while self.is_running:
                            message = await ws.recv()
                            self.last_message_time = int(time.time())
                            self._handle_message(message)
                    finally:
                        heartbeat_task.cancel()

            except Exception as e:
                was_connected = self.connected
                self.connected = False
                self.reconnect_count += 1
                err_msg = f"WebSocket connection error: {e}. Reconnecting in {backoff}s..."
                logger.warning(err_msg)
                if was_connected and self.on_disconnect:
                    try:
                        self.on_disconnect(str(e))
                    except Exception:
                        pass
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def _heartbeat(self, ws):
        """Sends ping every 25 seconds to keep connection alive."""
        try:
            while self.is_running:
                await asyncio.sleep(25)
                ping_msg = {"type": "ping"}
                await ws.send(json.dumps(ping_msg))
                self.last_heartbeat_time = int(time.time())
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.debug(f"Heartbeat send failed: {e}")

    def _handle_message(self, message_str: str):
        try:
            msg = json.loads(message_str)
            msg_type = msg.get("type", "")

            if msg_type == "pong" or msg_type == "subscriptions":
                return

            channel = msg.get("type", "") or msg.get("channel", "")

            # 1. Ticker price update (Delta v2/ticker sends type="v2/ticker")
            if "ticker" in channel or "v2/ticker" in str(msg.get("type", "")):
                mark_price = msg.get("mark_price") or msg.get("close") or msg.get("spot_price")
                quotes = msg.get("quotes") or {}
                best_bid = quotes.get("best_bid")
                best_ask = quotes.get("best_ask")
                funding_rate = msg.get("funding_rate")

                if mark_price is not None:
                    price = float(mark_price)
                    ts = int(msg.get("timestamp", time.time() * 1e6))
                    # Delta timestamps in ticker may be in microseconds
                    if ts > 1e12:
                        ts = int(ts // 1e6)
                    self.current_price = price

                    ticker_info = {
                        "mark_price": price,
                        "best_bid": float(best_bid) if best_bid is not None else price,
                        "best_ask": float(best_ask) if best_ask is not None else price,
                        "funding_rate": (float(funding_rate) / 100.0) if funding_rate is not None else None,
                        "timestamp": ts
                    }
                    self.latest_ticker = ticker_info

                    if self.on_price_update:
                        self.on_price_update(price, ts)
                    if self.on_ticker_update:
                        self.on_ticker_update(ticker_info)

            # 2. Candlestick update
            elif "candlestick" in channel or "candlestick" in str(msg.get("type", "")):
                candle_data = msg.get("candle") or msg
                if self.on_candle_close:
                    self.on_candle_close(candle_data)

        except Exception as e:
            logger.error(f"Error parsing WebSocket message: {e}")
