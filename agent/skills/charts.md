How to describe this chart:

- Quote numbers only from `summary` (or the query rows you were shown): lowest and
  highest with their labels, first → last, the biggest moves, top items and their shares.
  Never compute, total or bucket numbers yourself, and never describe rows you weren't
  shown. Ratios are quoted as given ("after_vs_before": 2.72 = 2.7x).
- A share's moves are in percentage points (`change_pts`): "+2.2 pts", not "+14.6%".
- Check the chart covers what was asked. If it covers more (all years when the user asked
  for the last 2), don't describe the part as if the chart showed it — call build_query
  again with the right range and chart that.
- Say what the data shows, nothing more: "orders double in Nov–Dec while freight per order
  stays flat" is data; "holiday shopping" is a guess — leave it out.
- Keep it short: a few lines on the overall level, the range and the notable moves.
