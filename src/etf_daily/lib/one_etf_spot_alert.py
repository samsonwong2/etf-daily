"""One-name example: AkShare last price against two hand-copied cards.

SH518880 黄金ETF华安, copied from the 2026-11-18 rules7 checklist.
The row is 持仓. These prices do not create an order. The text only speaks.
"""

from __future__ import annotations

from dataclasses import dataclass


EXAMPLE_CODE = "SH518880"
EXAMPLE_NAME = "黄金ETF华安"
EXAMPLE_SHORT = "黄金ETF"
EXAMPLE_NOTE = "持仓。这两个价格不产生新的买单。"


@dataclass(frozen=True)
class Card:
    kind: str
    price: float
    status: str


EXAMPLE_CARDS: tuple[Card, ...] = (
    Card("因果P95", 7.8234, "今天已是买点"),
    Card("EWMA", 7.7941, "今天已是买点"),
)


def sentence(card: Card) -> str:
    return f"{EXAMPLE_SHORT} 碰到 {card.price:.4f}，{card.status}。"


def side(last: float, card: Card) -> str:
    if last <= card.price:
        return "在价下"
    return "在价上"


def crossed(stored: float | None, card: Card, last: float) -> bool:
    """True when the stored print was above the card and this print is not.

    A missing stored price is the first sample. It does not count as a cross.
    """
    if stored is None:
        return False
    return stored > card.price and last <= card.price


def format_once(last: float, *, volume: float | None, source: str, captured_at: str) -> str:
    """Current reading. Not a fresh cross."""
    vol = "—" if volume is None else f"{volume:.0f}"
    lines = [
        f"{EXAMPLE_CODE} {EXAMPLE_NAME}",
        f"最新价 {last:.4f}  成交额 {vol}  来源 {source}  {captured_at}",
        EXAMPLE_NOTE,
        "下面是现况，不是新的穿价。",
    ]
    for card in EXAMPLE_CARDS:
        lines.append(f"{card.kind} {card.price:.4f}  {side(last, card)}")
        if last <= card.price:
            lines.append(sentence(card))
    return "\n".join(lines)
