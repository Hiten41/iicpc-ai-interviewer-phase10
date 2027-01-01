# Reading the checks

A harness pass covers formats, evidence references and deadlines. The starter scripts use placeholder or deliberately weak answers. Their rankings test reproducibility and provide no independent measure of hiring quality.

## Technical grades

In the saved T4 run, 27 of 60 answers matched their provisional labels. These were five variants of each of 12 questions across six packages. Three of 12 correct paraphrases received full credit. Of five full awards, four went to correct answers and one went to a wrong answer. None went to the 12 incomplete answers. The grader marked 13 of 24 correct answers incorrect. All target lines were retrieved for nine questions, yet 22 of those 45 answers were misgraded. The panel had already been inspected during CPU testing. Independent human adjudication is outstanding.

## Interpreting report fields

The report's `heuristics` entries contain raw signals, thresholds, decisions and origins. Some technical entries summarize several routes in one sentence. Use the turn checks and the specific decision path when interpreting them. The scores are engineering cutoffs, without probability calibration. The following table supplements the short report text.

| Signal | How it affects the result | Source of rule |
|---|---|---|
| NLI entailment of a derived fact | At least 0.80 with qualifiers and an anchored source range can support a fact | Derived fact fallback in [semantics.py](../engine/semantics.py) |
| Direct fact entailment or overlap | At least 0.88 entailment can support a fact. Overlap of at least 0.60 with two shared terms, matching action and no negation can support partial credit | Fact matching in [judge.py](../engine/judge.py) |
| Independent executable and natural-language checks | Both must reach 0.92 for the same relation on the paired route. The single-score claim check also uses 0.92 | Conservative claim checks in [assessment.py](../engine/assessment.py) |
| Three judgments, requested outcomes, checked claims and scope | Full credit can survive an inherited full grade with clean matched outcomes despite two opposing votes. Other routes can require two votes including comparison or unanimity. A valid closed scalar contract can replace this decision before final public checks | Replay policy on exposed examples in [phase10.py](../engine/phase10.py) |
| Distinct patches, checks, evidence and denials | Positive ownership needs at least two distinct paths, commits, edit quotes and checks plus supported behavior at level 2 or higher on a relevant path. Negative ownership requires project denials on at least two distinct questions without contribution claims | Corroboration rules in [system10.py](../engine/system10.py) |

One false full award followed a reversed generated description of two stream branches. All target lines were available. The claim and alignment checks repeated the error and an inherited full grade survived the opposing votes. The judgments share a model and can fail together. Review the actual cited branch before relying on a disputed grade. Public summaries can truncate long traces and do not expose every intermediate model score.
