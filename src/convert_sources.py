"""Normalize the public RDS speech file and TidyTuesday's Voeten CSV mirror."""
from pathlib import Path
import pandas as pd
import pycountry
import pyreadr

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"data"/"raw"

def main():
    rds=RAW/"UNGDC.rds"
    if not rds.exists(): raise SystemExit(f"Missing {rds}")
    speech=next(iter(pyreadr.read_r(str(rds)).values()))
    speech.to_csv(RAW/"ungdc.csv",index=False)
    votes=pd.read_csv(RAW/"unvotes.csv",low_memory=False)
    rolls=pd.read_csv(RAW/"roll_calls.csv",low_memory=False)[["rcid","session"]]
    votes=votes.merge(rolls,on="rcid",how="inner",validate="many_to_one")
    alpha2={c.alpha_2:c.alpha_3 for c in pycountry.countries}
    historical={"US":"USA","CS":"CSK","DD":"DDR","YD":"YMD","YU":"YUG"}
    # Namibia's rows in this mirror lack country_code but have an unambiguous name.
    votes.loc[votes.country.eq("Namibia") & votes.country_code.isna(),"country_code"]="NA"
    votes["country3"]=votes.country_code.map(alpha2).fillna(votes.country_code.map(historical))
    name_fallback={"Federal Republic of Germany":"DEU","Yemen Arab Republic":"YEM","Zanzibar":"TZA"}
    votes["country3"]=votes.country3.fillna(votes.country.map(name_fallback))
    missing=sorted(votes.loc[votes.country3.isna(),"country"].dropna().unique())
    if missing: print("Dropping vote entities without ISO3 mapping:",missing)
    votes=votes.dropna(subset=["country3"])
    votes[["country3","session","vote","rcid"]].rename(columns={"country3":"country_code"}).to_csv(RAW/"UNVotes.csv",index=False)
    print(f"Converted {len(speech):,} speeches and {len(votes):,} votes; vote sessions {rolls.session.min()}–{rolls.session.max()}")

if __name__=="__main__":main()
