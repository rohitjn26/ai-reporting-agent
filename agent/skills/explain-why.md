How to answer from this result (explain_change / explain_average):

- Say WHERE and HOW MUCH — the data can't show why. Use only what this result contains:
  no causes it didn't test ("holidays", "quality issues", "smaller batches"), not even as
  "likely" or "could be due to". If one is worth checking, run the comparison that tests it.
- Lead with "note" when there is one, and keep the explanation short.

explain_change (a total or an average between two periods):
- One line on which window was compared (`compare_basis`, `compare_period`) and one
  alternative, e.g. "Compared with Mar–Dec 2019 (the 10 months just before) — want the
  same period last year instead?". Mention "length_note" if present.
- Then a few lines: the change (before → after), the dimension and values that account
  for most of it with their share of the change, and what `inside_top` adds. For an
  average, say how much is make-up (`make_up_part`) vs within-member differences.
- "no_driver": say plainly that nothing checked explains the change, and name a few
  dimensions checked — never fill the gap ("it was uniform", campaigns, one organization).

explain_average (what an average depends on, or why a group differs):
- Say what is counted (`per`, and `why_per` if given), and "based on a N% sample" when
  `sample` is set.
- A comparison: how much of the gap the top dimension's make-up explains; with "note",
  the group differs across the board — say exactly that.
- A tree: narrate it top-down with numbers. Only its splits are drivers. Dimensions in
  `checked` without a split did NOT move the average by `minimum_effect`: say "nothing
  else checked explains it", never "secondary impact".

To chart it, pass `chart_query` to query_cube unchanged, then create_chart.
