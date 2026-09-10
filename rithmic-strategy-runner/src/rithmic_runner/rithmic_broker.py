"""Live broker backed by the Rithmic Protocol Buffer API (via ``async_rithmic``).

Notes on the wire format, verified against async_rithmic 1.6.x:

* ``on_tick`` delivers a ``dict`` produced by protobuf ``MessageToDict``. Fields
  equal to their proto3 default are **omitted**, and 64-bit ints arrive as
  strings, so every read goes through ``.get()`` with a coercion.
* ``on_exchange_order_notification`` delivers the raw protobuf message, not a
  dict. Fills are the notifications whose ``notify_type`` is ``FILL``.
* ``user_tag`` round-trips the ``order_id`` we submit, which is how fills are
  correlated back to intents.
* ``manual_or_auto`` is set to ``AUTO``: Rithmic requires automated order flow to
  be flagged as such. Do not change this for a strategy that trades on its own.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from .broker import Broker
from .config import RithmicConfig
from .models import Fill, Instrument, OrderIntent, Side, Tick


def _as_int(value: Any, default: int = 0) -> int:
    # uint64/int64 fields arrive as strings out of MessageToDict.
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class RithmicBroker(Broker):
    def __init__(self, config: RithmicConfig, account_id: str | None = None) -> None:
        self.config = config
        self.account_id = account_id
        self._client: Any = None
        self._instrument: Instrument | None = None
        self._stop = asyncio.Event()

    async def connect(self) -> None:
        from async_rithmic import OrderPlacement, RithmicClient

        self._client = RithmicClient(
            user=self.config.user,
            password=self.config.password,
            system_name=self.config.system_name,
            app_name=self.config.app_name,
            app_version=self.config.app_version,
            url=self.config.gateway,
            manual_or_auto=OrderPlacement.AUTO,
        )
        self._client.on_tick += self._handle_tick
        self._client.on_exchange_order_notification += self._handle_order_notification
        await self._client.connect()

        if self.account_id is None:
            accounts = await self._client.list_accounts()
            if not accounts:
                raise RuntimeError("Rithmic login returned no tradable accounts")
            self.account_id = accounts[0].account_id

    async def resolve_front_month(self, root: str, exchange: str) -> str:
        """Turn a product root (``ES``) into the active contract (``ESZ6``)."""
        return await self._client.get_front_month_contract(root, exchange)

    async def subscribe(self, instrument: Instrument) -> None:
        from async_rithmic import DataType

        self._instrument = instrument
        await self._client.subscribe_to_market_data(
            symbol=instrument.symbol,
            exchange=instrument.exchange,
            data_type=DataType.LAST_TRADE,
        )

    async def submit(self, intent: OrderIntent) -> None:
        from async_rithmic import OrderDuration, OrderType, TransactionType

        transaction = (
            TransactionType.BUY if intent.side is Side.BUY else TransactionType.SELL
        )
        await self._client.submit_order(
            order_id=intent.order_id,
            symbol=intent.symbol,
            exchange=intent.exchange,
            qty=intent.qty,
            transaction_type=transaction,
            order_type=OrderType.MARKET,
            duration=OrderDuration.DAY,
            account_id=self.account_id,
        )

    async def run(self) -> None:
        await self._stop.wait()

    async def stop(self) -> None:
        self._stop.set()

    async def flatten(self) -> None:
        """Cancel working orders and exit the position. Used on halt/shutdown."""
        if self._client is None or self._instrument is None:
            return
        await self._client.cancel_all_orders(account_id=self.account_id)
        await self._client.exit_position(
            symbol=self._instrument.symbol,
            exchange=self._instrument.exchange,
            account_id=self.account_id,
        )

    async def disconnect(self) -> None:
        if self._client is not None:
            await self._client.disconnect()

    async def _handle_tick(self, data: dict) -> None:
        from async_rithmic import DataType

        if data.get("data_type") != DataType.LAST_TRADE:
            return
        price = data.get("trade_price")
        if price is None:
            # A last-trade message with no price (presence bits unset) carries
            # only housekeeping fields; there is nothing to aggregate.
            return

        await self._emit_tick(
            Tick(
                symbol=data.get("symbol", ""),
                exchange=data.get("exchange", ""),
                price=float(price),
                size=_as_int(data.get("trade_size"), 0),
                timestamp=data.get("datetime") or datetime.now(timezone.utc),
            )
        )

    async def _handle_order_notification(self, response: Any) -> None:
        from async_rithmic import ExchangeOrderNotificationType, TransactionType

        if response.notify_type != ExchangeOrderNotificationType.FILL:
            return

        side = (
            Side.BUY
            if response.transaction_type == TransactionType.BUY
            else Side.SELL
        )
        timestamp = (
            datetime.fromtimestamp(response.ssboe, tz=timezone.utc)
            if response.ssboe
            else datetime.now(timezone.utc)
        )
        await self._emit_fill(
            Fill(
                order_id=response.user_tag,
                symbol=response.symbol,
                side=side,
                qty=int(response.fill_size),
                price=float(response.fill_price),
                timestamp=timestamp,
            )
        )
