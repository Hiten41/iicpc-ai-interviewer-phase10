"""Secondary replay after the strict experiment. Never overrides the public endpoint."""


def recover(a):
    published = a["public_label"]
    if "reference" not in a or published in {"correct", "irrelevant"}:
        return published
    # Keep all source checks. No upgrade after a public veto, a detected
    # contradiction, an unsupported extra effect or an unusable proposal.
    if (a["public_check"] != "retained" or not a["allow"] or a["effect"] or a["conflict"]):
        return published
    direct = a["direct"]["label"]
    other = [a["reconciled"]["label"], a["compare"]["label"]]
    claims = {f["original"].strip().casefold() for f in a["frames"] if f["asserted"]}
    if (direct == "correct" and "correct" in other and len(claims) >= 2
            and a["arms"]["majority"] == "correct"):
        return "correct"
    # Do not turn a contested code reading into a confident accusation.
    if published == "incorrect" and direct == "correct":
        return "unsupported"
    return published
