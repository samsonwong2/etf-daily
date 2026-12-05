"""Offline checks for the one-ETF AkShare card reading."""

from etf_daily.lib.one_etf_spot_alert import EXAMPLE_CARDS, crossed, format_once, sentence


def test_sentence_uses_the_card_price_and_status():
    causal, ewma = EXAMPLE_CARDS
    assert sentence(causal) == "黄金ETF 碰到 7.8234，今天已是买点。"
    assert sentence(ewma) == "黄金ETF 碰到 7.7941，今天已是买点。"


def test_format_once_speaks_when_last_is_at_or_below_both_cards():
    text = format_once(7.7390, volume=1_000_000, source="akshare_sina_spot", captured_at="2026-11-18T15:00:00")
    assert "最新价 7.7390" in text
    assert "现况，不是新的穿价" in text
    assert "黄金ETF 碰到 7.8234，今天已是买点。" in text
    assert "黄金ETF 碰到 7.7941，今天已是买点。" in text
    assert "不产生新的买单" in text


def test_format_once_stays_quiet_above_both_cards():
    text = format_once(8.0, volume=None, source="akshare_sina_spot", captured_at="2026-11-18T10:00:00")
    assert "在价上" in text
    assert "碰到" not in text
    assert "成交额 —" in text


def test_cross_needs_a_stored_price_above_the_card():
    card = EXAMPLE_CARDS[0]
    assert crossed(None, card, 7.70) is False
    assert crossed(7.90, card, 7.80) is True
    assert crossed(7.80, card, 7.70) is False
    assert crossed(7.90, card, 7.8234) is True
