"""Join speeches to country-session US voting alignment targets."""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "panel.csv"

def pick(columns, candidates, description):
    lookup = {str(c).strip().lower(): c for c in columns}
    for name in candidates:
        if name in lookup:
            return lookup[name]
    raise ValueError(f"Can't find {description}; got columns {list(columns)}")

def load_votes(path):
    df = pd.read_csv(path, low_memory=False)
    country = pick(df.columns, ["country_code", "ccode", "iso3", "iso3c", "countrycode"], "country code")
    session = pick(df.columns, ["session", "ses"], "session")
    vote = pick(df.columns, ["vote", "vote_code"], "vote")
    rcid = pick(df.columns, ["rcid", "roll_call_id", "vote_id"], "roll-call id")
    df = df[[country, session, vote, rcid]].rename(columns={country:"country", session:"session", vote:"vote", rcid:"rcid"})
    df["country"] = df.country.astype(str).str.strip().str.upper()
    df["session"] = pd.to_numeric(df.session, errors="coerce")
    raw = df.vote.astype(str).str.strip().str.lower()
    # Voeten's numeric codes: 1=yes, 2=abstain, 3=no, 8=absent, 9=not a member.
    mapping = {"1":"yes", "2":"abstain", "3":"no", "8":"absent", "9":"absent", "yes":"yes", "no":"no", "abstain":"abstain", "absent":"absent"}
    df["vote"] = raw.map(mapping).fillna(raw)
    df = df.dropna(subset=["session", "rcid"])
    df["session"] = df.session.astype(int)
    us = df[df.country.eq("USA")][["session", "rcid", "vote"]].rename(columns={"vote":"us_vote"})
    joined = df.merge(us, on=["session", "rcid"], how="inner", validate="many_to_one")
    valid = joined.vote.isin(["yes", "no"]) & joined.us_vote.isin(["yes", "no"])
    joined = joined.loc[valid].copy()
    joined["aligned"] = joined.vote.eq(joined.us_vote).astype(int)
    return joined.groupby(["country", "session"], as_index=False).agg(alignment=("aligned", "mean"), n_comparable_votes=("aligned", "size"))

def main():
    speech_path, vote_path = RAW / "ungdc.csv", RAW / "UNVotes.csv"
    if not speech_path.exists() or not vote_path.exists():
        raise SystemExit(f"Place UNGDC cleaned.csv at {speech_path} and Voeten UNVotes.csv at {vote_path} (see README).")
    speeches = pd.read_csv(speech_path, low_memory=False)
    cc = pick(speeches.columns, ["ccode_iso", "iso3", "iso3c"], "UNGDC ISO3 country code")
    sess = pick(speeches.columns, ["session"], "UNGDC session")
    txt = pick(speeches.columns, ["text", "speech"], "speech text")
    yearcol = pick(speeches.columns, ["year"], "speech year")
    speeches = speeches[[cc, sess, yearcol, txt]].rename(columns={cc:"country", sess:"session", yearcol:"year", txt:"text"})
    speeches["country"] = speeches.country.astype(str).str.strip().str.upper()
    speeches["session"] = pd.to_numeric(speeches.session, errors="coerce")
    speeches["text"] = speeches.text.fillna("").astype(str).str.strip()
    speeches = speeches.dropna(subset=["session"]).query("text != ''").copy()
    speeches["session"] = speeches.session.astype(int)
    votes = load_votes(vote_path)
    # Exclude the US itself: its alignment with itself is tautologically 1.0.
    panel = speeches[speeches.country.ne("USA")].merge(votes, on=["country", "session"], how="inner", validate="one_to_one")
    panel = panel[(panel.session >= 1) & (panel.session <= 77)].sort_values(["session", "country"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUT, index=False)
    print(f"Saved {len(panel):,} speech-session rows to {OUT}")
    print("Rows by split:", {k:int(v) for k,v in panel.groupby(panel.session.map(lambda s: 'train' if s<=60 else 'validation' if s<=68 else 'test')).size().items()})
    print("Vote denominator by session (min/median/max):", panel.groupby("session").n_comparable_votes.sum().agg(["min","median","max"]).to_dict())

if __name__ == "__main__": main()
