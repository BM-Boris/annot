# Annot

Lightweight Python helpers to annotate untargeted metabolomics feature tables for LC-MS and GC-MS. The package ships with bundled reference libraries (HMDB- and T3DB-derived LC masses/formulas, an RT-aware LC library, and a GC library with RT anchors or your own library) and matching routines that return best hits plus candidate lists.

Web app: [annot.dev](https://annot.dev)

## Installation

```bash
pip install annot-ms
```

Requires Python 3.10+, `pandas`, `numpy`, and `tqdm` (installed automatically).

## Quick start

```python
from annot import run_lc, run_gc

# LC-MS against HMDB-style masses
results_lc = run_lc(
    data="features_lc.tsv",
    sep="\t",
    mz_col="mz",
    ion_mode="pos",        # or "neg"
    lib="hmdb",            # "t3db" for toxicants, or "annot" for RT-aware LC matching
    save="annotations_lc.csv",
)

# GC-MS with RT anchoring
results_gc = run_gc(
    data="features_gc.tsv",
    sep="\t",
    mz_col="mz",
    rt_col="rt",           # retention time in seconds
    save="annotations_gc.csv",
)
```

## Input expectations

- LC-MS: provide `mz`. Include `rt` (seconds) for libraries with RT or to enable adduct refinement.
- GC-MS: tabular file with `mz` and `rt` columns (RT in seconds).
- Columns are selected by name via `mz_col` / `rt_col`.
- Returned tables contain matched rows only. Extra input columns are not included in the output.

## LC-MS annotation

- `lib="hmdb"` and `lib="t3db"` match feature m/z to monoisotopic masses and common adducts (pos: `[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`; neg: `[M-H]-`, `[M-2H]2-`, `[M+Cl]-`).
- Restrict defaults with `adducts=["[M+H]+"]` or extend any selection with `extra_adducts={"[M+2H]2+": (2.014552, 2)}` (mass shift in Da, absolute charge). Both apply to HMDB/T3DB and RT library expansion.
- `lib="annot"` uses the internal LC library (`annot/data/lc_lib.csv`) with observed RTs; matches on both m/z and RT.
- Matching: `mz_diff=5e-6` (5 ppm), `time_diff=0.05` (5% RT), capped at `max_rt_error=45.0` seconds after shift correction. For Annot, `shift="auto"` uses Glutamine; a numeric shift is in seconds.
- **Refinement:** With feature RT, `run_lc` reranks candidates using other adducts within `time_range=2.0` seconds. Extra error vs. the original top hit is limited to `max_ppm_increase=1.0` ppm; `max_rt_increase=None` adds no further RT limit. Set `refine=False` to disable.
- **Expansion:** With library RT, refinement also looks for adducts among unmatched peaks. `annotation_source` distinguishes `reference` from `adduct_expansion`. Inferred hits use predicted m/z for ppm and leave `distance` blank.
- Output: `mz`, `rt` (when used), `annotation`, `adduct`, `ppm_error`, `formula`, `distance`, `candidates`. Refinement counts (`adduct_support`) and lists (`adduct_list`) other co-eluting adducts.

## GC-MS annotation

- Uses the bundled GC library (`annot/data/gcms_lib.csv`) with m/z and RT anchors.
- `shift="auto"` estimates RT shift from p,p'-DDE anchors (falls back to 0 if not found); provide a float to override.
- Peaks are filtered into groups within `time_range` (seconds) and require `ngroup` members (defaults: 2.0 sec, 3 peaks). Groups containing `mz0` are preferred.
- Tolerances: `mz_diff` (relative, default 5e-6) and `time_diff` (relative RT, default 0.05).
- Output columns include selected `mz`/`rt` columns, `annotation`, `notes` (e.g., anchor labels), and `candidates` sorted by distance.

## Libraries

The package includes:

- `annot/data/hmdb.csv` - HMDB-based LC masses/formulas.  
- `annot/data/t3db.csv` - T3DB toxicant masses/formulas.
- `annot/data/lc_lib.csv` - internal LC library with RT/adduct info.  
- `annot/data/gcms_lib.csv` - GC library with RT anchors.  

Use `path` in `load_library_data` to load a custom file directly when needed.

## User libraries

Pass `library_path` to use a comma-separated CSV instead of a bundled library:

```python
results_lc = run_lc("features_lc.csv", sep=",", library_path="my_lc.csv")
results_gc = run_gc("features_gc.csv", sep=",", library_path="my_gc.csv")
```

- LC: required `mz`, `name`; optional `rt`, `adduct`, `formula`. Refinement requires library `adduct` labels and feature `rt`. For RT matching, fill in every library `rt`; otherwise omit it or leave it blank throughout.
- GC: required `mz`, `rt`, `name`, `ion`. Use ion labels such as `mz0`, `mz1`, `mz2`; existing grouping rules apply.
- Column order does not matter. `mz` is ion m/z, not neutral mass; `rt` is in seconds. Numeric values must be finite and positive; names and GC ion labels must be non-empty.
- For LC, `library_path` overrides `lib`. Direct matches ignore `ion_mode` and `adducts`; `ion_mode` sets the polarity for expansion.
- `shift="auto"` uses zero for user libraries; set a numeric shift in seconds to correct RT drift.

## Tips

- Keep input RT units consistent (seconds throughout).  
- Lower `mz_diff`/`time_diff` to tighten matches; increase when instrument error is higher.  
- Save outputs via the `save` argument to capture the annotated table as CSV.

## License

The ANNOT source code is licensed under the MIT License.
Bundled third-party chemical databases and reference
libraries are subject to their respective licensing terms.
