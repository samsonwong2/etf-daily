# 0001 趋势标签改为当日可见

状态：已接受

`merge_short_segments` 会在一段趋势凑满 `min_seg` 根之后，回头改写这段开始之前的标签。页面上的买卖、净值、胜率和色带因此用到了当时还看不到的信息。

现在 `finalize_regime_labels` 改走 `merge_short_segments_asof`。一段上涨或下跌要连续 `min_seg` 根，才从确认日起生效。确认前保持当时已经生效的标签；序列开头没有左邻时视为横盘。横盘当天生效。之后的日子不再改写已经画过的标签。`merge_short_segments` 还留着，只给事后对照，不进页面，也不进训练用的方法标签。

`METHOD_IMPL_VERSION` 升到 `strict_vrev_nearstack_v2`。新的训练缓存目录和旧目录并列，旧目录留着回滚。`TRUTH_VERSION` 不动，事后真值仍然只用来给训练打分。

页面标题写明「趋势自确认日（连续 ≥ min_seg 根）起上色」。
