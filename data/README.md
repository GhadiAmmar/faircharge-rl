# Data (owner: B)

| Path | What | Committed |
|---|---|---|
| `raw/` | ACN-Data downloads (Caltech, 1 Nov 2018 to 31 Dec 2019) | No (gitignored) |
| `sessions.parquet` | Cleaned sessions, one row per charging session | Yes |
| `prices.parquet` | Day-ahead prices on the 15-minute grid | Yes |
| `scenarios_val.json`, `scenarios_test.json` | Fixed evaluation scenarios (tag `scenarios-v1`; never regenerate) | Yes |
| `synth/` | Synthetic sessions and prices with the same schema (Fri 16:00) | Yes |
| `expert/oracle_train.npz` | Oracle-labelled states for behaviour cloning (D) | Yes |

Only C loads `scenarios_test.json`, once, in task C6.

## Schema (Playbook 3.2)

`sessions.parquet`

| Column | Type | Meaning |
|---|---|---|
| `session_id` | str | ACN sessionID (or `synth_####`) |
| `day` | date | Local calendar day of arrival (America/Los_Angeles) |
| `split` | str | train / val / test, by day, temporal |
| `arr_step`, `dep_step` | int16 | Arrival and real departure on the 15-min grid, 0-96; dep_step > arr_step; capped at 96 |
| `est_dep_step` | int16 | User's estimated departure step (or dep_step if no estimate); used by agents and rules |
| `req_kwh` | float32 | Requested energy (kWhRequested, else kWhDelivered), clipped to (0, 7 kW x stay hours] |
| `req_source` | str | user / delivered |
| `kwh_delivered_real` | float32 | What ACN actually delivered (data card only) |

`prices.parquet`: one row per price day and 15-minute step: `price_day` (date), `step` (int16), `eur_per_kwh`
(float32), plus a `split` column.

`scenarios_{split}.json`: a list of `{"day", "thin_seed", "price_day"}`, plus the global thinning probability `q`.

`expert/oracle_train.npz` (D): `obs` (N, 121) float32; `action` (N, 17) float32 in priority mode; `day_idx`, `step` (N,) int.

## Online-policy note (B1 review)

Some session fields use information that would not be known at arrival in a live deployment:

- `dep_step` is the real disconnect time (used only for environment transitions, never shown to agents).
- `est_dep_step` and `req_kwh` come from the latest `userInputs` entry when present; that entry can be edited after connection.
- When there is no user estimate, `est_dep_step` falls back to the real departure.

These choices follow Playbook 2.1 / 3.2. Counts (share of user-requested energy, share of sessions where estimate ≠ real departure, requests clipped) belong in `DATASET_NOTES.md` (B2). Online policy results should be described as using the schema above, not as a fully causal arrival-time observation.
