# Static reference tables (maintained by hand)

* `teams.csv`: FastF1 team name -> team lineage, so a team keeps its history through
  renames (Toro Rosso -> AlphaTauri -> RB -> Racing Bulls, Force India -> Racing Point
  -> Aston Martin, Renault -> Alpine, Sauber -> Alfa Romeo -> Kick Sauber -> Audi).
* `power_units.csv`: power-unit manufacturer per season and lineage. 2022–2025 Red Bull
  and AlphaTauri/RB units are listed as "Honda RBPT". `aduo_from_round` marks the first
  round after a manufacturer was granted extra development under the 2026 ADUO rules;
  it is empty until filled in from official FIA communications.
