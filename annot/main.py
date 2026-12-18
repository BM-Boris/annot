import pandas as pd
import numpy as np
from tqdm import tqdm
from importlib import resources

from ._refine import _lc_adducts, _refine_lc, _refine_lc_ref


def _read_csv_with_fallback(path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(
        path,
        low_memory=False,
        encoding="utf-8",
        encoding_errors="ignore",
    )


def load_library_data(
    library_type: str = "lc",
    path: str | None = None,
) -> pd.DataFrame:
    """
    Load the appropriate library file depending on the library_type.

    Parameters
    ----------
    library_type : {"gc", "lc", "t3db", "annot"}
        - "gc": loads data/gcms_lib.csv (GC-MS library with RT).
        - "lc": loads hmdb.csv (LC-MS library with monoisotopic masses).
        - "t3db": loads data/t3db.csv (T3DB library with monoisotopic masses).
        - "annot": loads data/lc_lib.csv (internal LC-MS annotated library with RT).
    path : str or None, default None
        Optional explicit path to a library file. If provided, it overrides the
        default file selected by `library_type`.

    Returns
    -------
    pandas.DataFrame
        Loaded library table.
    """
    if library_type not in {"gc", "lc", "t3db", "annot"}:
        raise ValueError("library_type must be 'gc', 'lc', 't3db', or 'annot'")

    if path is None:
        if library_type == "gc":
            filename = "data/gcms_lib.csv"
        elif library_type == "lc":
            filename = "data/hmdb.csv"
        elif library_type == "t3db":
            filename = "data/t3db.csv"
        else:
            filename = "data/lc_lib.csv"
        resource = resources.files(__package__).joinpath(filename)
        with resources.as_file(resource) as resource_path:
            return _read_csv_with_fallback(resource_path)

    return _read_csv_with_fallback(path)


def _load_user_library(path, gc=False):
    library = _read_csv_with_fallback(path)
    required = ["mz", "name", "rt", "ion"] if gc else ["mz", "name"]
    missing = [col for col in required if col not in library.columns]
    if missing:
        raise ValueError("Missing required library column(s): " + ", ".join(missing))
    if library.empty:
        raise ValueError("User library must contain at least one row")
    if not gc and "rt" in library.columns:
        if library["rt"].fillna("").astype(str).str.strip().eq("").all():
            library = library.drop(columns="rt")
    for col in ("mz", "rt"):
        if col in library.columns:
            library[col] = pd.to_numeric(library[col], errors="coerce")
            if not (np.isfinite(library[col]) & (library[col] > 0)).all():
                raise ValueError(
                    f"Library '{col}' must contain finite positive numbers in every row"
                )
    for col in (["name", "ion"] if gc else ["name"]):
        library[col] = library[col].fillna("").astype(str)
        if library[col].str.strip().eq("").any():
            raise ValueError(f"Library '{col}' must be non-empty in every row")
    if not gc:
        for col in ("adduct", "formula"):
            if col not in library.columns:
                library[col] = None
            library[col] = library[col].astype(object).where(library[col].notna(), None)
    return library


def pre_process(features: pd.DataFrame, lib_gc: pd.DataFrame):
    """
    Preprocess feature and GC library tables for GC-MS matching.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with m/z and RT in the first two columns.
    lib_gc : pandas.DataFrame
        GC-MS library table, first two columns are m/z and RT.

    Returns
    -------
    tuple of numpy.ndarray
        (feature_mz, feature_rt, library_mz, library_rt)
    """
    features.dropna(subset=[features.columns[0], features.columns[1]], inplace=True)

    mz_array = features.iloc[:, 0].to_numpy().astype("float64")
    time_array = features.iloc[:, 1].to_numpy().astype("float64")
    lib_mz_array = lib_gc.iloc[:, 0].to_numpy().astype("float64")
    lib_time_array = lib_gc.iloc[:, 1].to_numpy().astype("float64")

    return mz_array, time_array, lib_mz_array, lib_time_array


def run_lc(
    data: str,
    sep: str = "\t",
    mz_col: str = "mz",
    rt_col: str = "rt",
    save: str | None = None,
    mz_diff: float = 5e-6,
    time_diff: float = 0.05,
    ion_mode: str = "pos",
    adducts: list[str] | None = None,
    lib: str = "hmdb",
    shift: str | float = "auto",
    show_progress: bool = True,
    library_path: str | None = None,
    refine: bool = True,
    time_range: float = 2.0,
    max_ppm_increase: float = 1.0,
    max_rt_increase: float | None = None,
    *,
    max_rt_error: float = 45.0,
    extra_adducts: dict[str, tuple[float, int]] | None = None,
) -> pd.DataFrame:
    """
    Annotate LC-MS data by matching m/z features to a mass-only library
    (HMDB/T3DB + adduct matching) or the internal annotated LC library with RT.

    Parameters
    ----------
    data : str
        Path to the input feature table (CSV/TSV).
    sep : str, default "\\t"
        Column separator for the input file.
    mz_col : str, default "mz"
        Name of the m/z column in the input feature table.
    rt_col : str, default "rt"
        Name of the retention time column when matching RT.
    save : str or None, default None
        If provided, save the annotated table to this path (CSV).
    mz_diff : float, default 5e-6
        Maximum allowed relative m/z difference for a match.
    time_diff : float, default 0.05
        Maximum relative RT difference, also capped by max_rt_error.
    ion_mode : {"pos", "neg"}, default "pos"
        Ionization mode:
          - "pos": positive ESI, uses [M+H]+, [M+Na]+, [M+NH4]+, [M+K]+ by default.
          - "neg": negative ESI, uses [M-H]-, [M-2H]2-, and [M+Cl]- by default.
    adducts : list of str or None, default None
        Subset of default adducts for HMDB/T3DB and RT library expansion.
        Reference ion m/z values are matched directly.
    lib : {"hmdb", "t3db", "annot"}, default "hmdb"
        Which bundled LC library to use. Overridden by library_path.
    shift : {"auto", float}, default "auto"
        RT shift in seconds when matching RT. If "auto", infer using Glutamine
        for lib="annot"; use zero for a user library.
    library_path : str or None, default None
        User CSV overriding lib: required mz/name, optional rt/adduct/formula.
        mz is ion m/z; a populated rt column enables RT matching in seconds.
    refine : bool, default True
        Use co-eluting adducts to rerank candidates when feature RT and
        adduct labels are available. RT libraries also expand direct matches.
    time_range : float, default 2.0
        Maximum RT difference in seconds between supporting features.
    max_ppm_increase : float, default 1.0
        Maximum extra mass error in ppm relative to the original top hit.
    max_rt_increase : float or None, default None
        Optional limit on extra RT error in seconds when reranking direct matches.
    max_rt_error : float, default 45.0
        Absolute RT tolerance in seconds after shift correction.
    extra_adducts : dict or None, default None
        Add to the selected adducts using label: (mass shift in Da, absolute charge),
        e.g. {"[M+2H]2+": (2.014552, 2)}.

    Returns
    -------
    pandas.DataFrame
        Matched rows only. The output keeps the selected m/z and, when used, RT
        columns, with annotation columns appended:
          * annotation (best hit)
          * adduct (best adduct)
          * ppm_error (for the best hit)
          * formula (chemical formula of the best hit, if available)
          * candidates: ranked matches, best first
          * adduct_support and adduct_list when refined
          * annotation_source for refined RT library matches
    """
    lib = lib.lower()
    if library_path is not None:
        lib = "custom"
    elif lib not in {"hmdb", "t3db", "annot"}:
        raise ValueError("lib must be 'hmdb', 't3db', or 'annot'")
    if ion_mode not in {"pos", "neg"}:
        raise ValueError("ion_mode must be 'pos' or 'neg'")

    lib_lc = _load_user_library(library_path) if lib == "custom" else None
    uses_rt = lib == "annot" or (lib_lc is not None and "rt" in lib_lc.columns)
    if uses_rt and not 0 < max_rt_error < np.inf:
        raise ValueError("max_rt_error must be finite and positive.")

    if not uses_rt:
        print(f"[LC] Library: {lib.upper()}, ion_mode={ion_mode}, mz_diff={mz_diff}")
    else:
        print(
            f"[LC] Library: {lib.upper()}, ion_mode={ion_mode}, "
            f"mz_diff={mz_diff}, time_diff={time_diff}"
        )

    features = pd.read_csv(data, sep=sep)
    if mz_col not in features.columns:
        raise ValueError(f"mz_col '{mz_col}' not found in feature table")

    if uses_rt and rt_col not in features.columns:
        raise ValueError(f"rt_col '{rt_col}' not found in feature table for {lib} lib")
    refine = refine and rt_col in features.columns
    if refine and lib == "custom":
        refine = lib_lc["adduct"].fillna("").astype(str).str.strip().ne("").any()
    if (uses_rt or refine) and mz_col == rt_col:
        raise ValueError("Select different m/z and RT columns.")
    features = features[[mz_col, rt_col] if uses_rt or refine else [mz_col]].astype("float64")
    if refine:
        if not np.isfinite(features[rt_col]).all():
            raise ValueError("RT must contain finite numeric values.")
        tolerances = (time_range, max_ppm_increase)
        if max_rt_increase is not None:
            tolerances += (max_rt_increase,)
        if not all(np.isfinite(x) and x >= 0 for x in tolerances):
            raise ValueError("Refinement tolerances must be finite and non-negative.")
        if not 0 < mz_diff < 1:
            raise ValueError("mz_diff must be between 0 and 1.")

    if lib in {"hmdb", "t3db"} or (uses_rt and refine):
        used_adducts = _lc_adducts(ion_mode, adducts, extra_adducts)

    mz_array = features[mz_col].to_numpy()

    if lib_lc is None:
        library_type = "lc" if lib == "hmdb" else lib
        lib_lc = load_library_data(library_type)

    if lib == "custom":
        mass_col, name_col, formula_col = "mz", "name", "formula"
        lib_mz_array = lib_lc[mass_col].to_numpy()
        adduct_labels = lib_lc["adduct"].to_numpy()
        lib_time_array = lib_lc["rt"].to_numpy() if uses_rt else None
    elif lib in {"hmdb", "t3db"}:
        if lib == "hmdb":
            mass_col = "monisotopic_molecular_weight"
            name_col = "name"
            formula_col = "chemical_formula"
        else:
            mass_col = "MonoisotopicMass"
            name_col = "Name"
            formula_col = "Chemical Formula"
        lib_lc[mass_col] = pd.to_numeric(
            lib_lc[mass_col].astype(str).str.split().str[0],
            errors="coerce",
        )
        lib_lc = lib_lc.dropna(subset=[mass_col])
        lib_mz_array = lib_lc[mass_col].to_numpy()
        adduct_labels = None
        lib_time_array = None
    else:
        mass_col = "Mz_value"
        name_col = "Metabolite"
        formula_col = "Formula"
        rt_ref_col = "RT_sec"
        lib_lc[mass_col] = pd.to_numeric(
            lib_lc["MzAdduct"].astype(str).str.split().str[0],
            errors="coerce",
        )
        lib_lc["Adduct"] = lib_lc["MzAdduct"].astype(str).str.extract(
            r"\(([^)]*)\)",
            expand=False,
        )
        method_key = "HILIC+" if ion_mode == "pos" else "C18-"
        lib_lc = lib_lc[
            lib_lc["Method"]
            .astype(str)
            .str.contains(method_key, case=False, na=False)
        ]
        lib_lc = lib_lc.dropna(subset=[mass_col, rt_ref_col])
        lib_mz_array = lib_lc[mass_col].to_numpy()
        adduct_labels = lib_lc["Adduct"].fillna("").to_numpy()
        lib_time_array = pd.to_numeric(
            lib_lc[rt_ref_col],
            errors="coerce",
        ).to_numpy()

    lib_name_array = lib_lc[name_col].astype(str).to_numpy()
    lib_formula_array = (
        lib_lc[formula_col].to_numpy() if lib == "custom"
        else lib_lc[formula_col].astype(str).to_numpy()
    )

    # Configure adducts (mass-only LC modes)
    if lib in {"hmdb", "t3db"}:
        # Precompute theoretical m/z for each adduct (оптимизация пункта 7)
        theo_mz_by_adduct: dict[str, np.ndarray] = {}
        for adduct_name, (mass_shift, charge) in used_adducts.items():
            theo_mz_by_adduct[adduct_name] = (lib_mz_array + mass_shift) / charge
    else:
        theo_mz_by_adduct = {"": lib_mz_array} if not uses_rt else {}

    # RT shift for annot library
    rt_shift = 0.0
    if lib == "custom" and uses_rt:
        rt_shift = 0.0 if shift == "auto" else float(shift)
        print(f"[LC] User library RT shift: {rt_shift} sec (auto uses zero)")
    if lib == "annot":
        if shift == "auto":
            anchor_name = "glutamine"
            mask_anchor = lib_lc[name_col].str.lower() == anchor_name
            if not mask_anchor.any():
                print(f"[LC] Anchor {anchor_name} not found in library, shift set to 0")
            else:
                anchor_rows = lib_lc[mask_anchor]
                # prefer adduct compatible with ion mode
                if ion_mode == "pos":
                    anchor_rows = anchor_rows[
                        anchor_rows["Adduct"].str.contains("+", regex=False)
                    ]
                else:
                    anchor_rows = anchor_rows[
                        anchor_rows["Adduct"].str.contains("-", regex=False)
                    ]
                if anchor_rows.empty:
                    anchor_rows = lib_lc[mask_anchor]
                anchor_row = anchor_rows.iloc[0]
                ref_mz = float(anchor_row[mass_col])
                ref_rt = float(anchor_row[rt_ref_col])
                mz_vals = features[mz_col].to_numpy()
                rel_mz_anchor = np.abs(mz_vals - ref_mz) / ref_mz
                rt_vals = features[rt_col].to_numpy()
                hit_idx = np.where(rel_mz_anchor < mz_diff)[0]
                if hit_idx.size == 0:
                    print(
                        f"[LC] Anchor {anchor_name} not found in data within tolerances, shift set to 0"
                    )
                else:
                    k = int(hit_idx[np.argmin(rel_mz_anchor[hit_idx])])
                    rt_shift = float(rt_vals[k] - ref_rt)
                    print(
                        f"[LC] Auto shift from {anchor_name}: "
                        f"shift={rt_shift:.3f} sec (feature idx {k})"
                    )
        else:
            rt_shift = float(shift)
            print(f"[LC] Manual RT shift applied: {rt_shift} sec")

    if uses_rt:
        rt_tolerance = np.minimum(time_diff, max_rt_error / lib_time_array)
    candidates_all: list[list[dict] | None] = []

    for i_feat, mz in enumerate(tqdm(mz_array,disable=not show_progress)):
        candidates_raw: list[dict] = []

        if not uses_rt:
            # Используем заранее посчитанные theo_mz_by_adduct (пункт 7)
            for adduct_name, theo_mz in theo_mz_by_adduct.items():
                rel_error = np.abs((theo_mz - mz) / theo_mz)

                matched_indices = np.where(rel_error < mz_diff)[0]
                if matched_indices.size == 0:
                    continue

                for idx in matched_indices:
                    ppm = float(rel_error[idx] * 1e6)
                    name = lib_name_array[idx]
                    formula = (
                        lib_formula_array[idx] if lib == "custom"
                        else str(lib_formula_array[idx])
                    )
                    adduct_label = adduct_labels[idx] if lib == "custom" else adduct_name
                    candidates_raw.append(
                        {
                            "name": name,
                            "adduct": adduct_label,
                            "ppm": ppm,
                            "formula": formula,
                        }
                    )

        else:
            rt_val = float(features.iloc[i_feat][rt_col] - rt_shift)
            rel_mz = np.abs(lib_mz_array - mz) / lib_mz_array
            rel_rt = np.abs(lib_time_array - rt_val) / lib_time_array
            matched_indices = np.where(
                (rel_mz < mz_diff) & (rel_rt < rt_tolerance)
            )[0]

            if matched_indices.size > 0:
                distances = (lib_mz_array[matched_indices] - mz) ** 2 + 1e-7 * (
                    (lib_time_array[matched_indices] - rt_val) ** 2
                )
                for idx_pos, idx in enumerate(matched_indices):
                    ppm = float(rel_mz[idx] * 1e6)
                    name = lib_name_array[idx]
                    formula = lib_formula_array[idx]
                    adduct_label = (
                        adduct_labels[idx] if adduct_labels is not None else None
                    )
                    candidates_raw.append(
                        {
                            "name": name,
                            "adduct": adduct_label if adduct_label else None,
                            "ppm": ppm,
                            "dist": float(distances[idx_pos]),
                            "formula": formula,
                        }
                    )

                    if refine:
                        candidates_raw[-1]["_rt_error"] = abs(lib_time_array[idx] - rt_val)

        candidates_raw.sort(key=lambda c: c["dist"] if uses_rt else c["ppm"])
        candidates_all.append(candidates_raw or None)

    if refine:
        rt = features[rt_col].to_numpy()
        if uses_rt:
            expanded = _refine_lc_ref(
                candidates_all, mz_array, rt, ion_mode, used_adducts, mz_diff, time_range,
                max_ppm_increase, max_rt_increase,
            )
        else:
            _refine_lc(candidates_all, rt, time_range, max_ppm_increase)

    best = [cs[0] if cs else {} for cs in candidates_all]
    features["annotation"] = [c.get("name") for c in best]
    features["adduct"] = [c.get("adduct") for c in best]
    features["ppm_error"] = [c.get("ppm") for c in best]
    features["formula"] = [c.get("formula") for c in best]
    features["distance"] = [c.get("dist" if uses_rt else "ppm") for c in best]
    features["candidates"] = candidates_all
    if refine:
        features["adduct_support"] = [c.get("adduct_support", 0) for c in best]
        features["adduct_list"] = [c.get("adduct_list") for c in best]
        if uses_rt:
            features["annotation_source"] = "reference"
            if expanded:
                features.loc[expanded, "annotation_source"] = "adduct_expansion"
                features = pd.concat([features.drop(index=expanded), features.loc[expanded]])

    out = features.dropna(subset=["annotation"]).reset_index(drop=True)

    total_candidates = sum(
        len(c) for c in out["candidates"] if isinstance(c, list)
    )
    print(
        f"[LC] Annotated {len(out)} features; unique metabolites: "
        f"{out['annotation'].nunique()}; total candidate entries: {total_candidates}"
    )

    if save is not None:
        out.to_csv(save, index=False)

    return out


def run_gc(
    data: str,
    sep: str = "\t",
    mz_col: str = "mz",
    rt_col: str = "rt",
    save: str | None = None,
    shift: str | float = "auto",
    time_diff: float = 0.05,
    mz_diff: float = 5e-6,
    time_range: float = 2.0,
    ngroup: int = 3,
    show_progress: bool = True,
    library_path: str | None = None,
) -> pd.DataFrame:
    """
    Annotate GC-MS data by matching features to a reference library with RT anchoring.

    Parameters
    ----------
    data : str
        Path to the input feature table (CSV/TSV).
    sep : str, default "\\t"
        Column separator for the input file.
    mz_col : str, default "mz"
        Name of the m/z column in the input feature table.
    rt_col : str, default "rt"
        Name of the retention time column.
    save : str or None, default None
        If provided, save the annotated table to this path (CSV).
    shift : {"auto", float}, default "auto"
        If "auto", infer RT shift from p,p'-DDE for the bundled library;
        use zero for a user library. Numeric shifts are in seconds.
    time_diff : float, default 0.05
        Maximum allowed relative RT difference for a match.
    mz_diff : float, default 5e-6
        Maximum allowed relative m/z difference for a match.
    time_range : float, default 2.0
        RT window (in seconds) within which peaks are grouped.
    ngroup : int, default 3
        Minimum group size required to keep a group.
    library_path : str or None, default None
        User CSV with mz, rt (seconds), name, and ion (mz0, mz1, etc.).

    Returns
    -------
    pandas.DataFrame
        Matched rows only. The output keeps the selected m/z and RT columns,
        with annotation/notes and candidates appended, filtered to the best
        groups per chemical.
    """
    features = pd.read_csv(data, sep=sep)
    missing_cols = [col for col in (mz_col, rt_col) if col not in features.columns]
    if missing_cols:
        raise ValueError(
            "Missing required feature column(s): " + ", ".join(missing_cols)
        )

    features = features[[mz_col, rt_col]].astype("float64")

    print(
        f"[GC] mz_diff={mz_diff}, time_diff={time_diff}, "
        f"time_range={time_range}, ngroup={ngroup}, shift={shift}"
    )

    if library_path is None:
        lib_gc = load_library_data("gc")
    else:
        lib_gc = _load_user_library(library_path, gc=True)[["mz", "rt", "name", "ion"]]
        lib_gc = lib_gc.rename(columns={"rt": "time", "name": "Name", "ion": "note"})
        if shift == "auto":
            shift = 0.0
            print("[GC] User library: auto shift uses zero")
    mz_array, time_array, lib_mz_array, lib_time_array = pre_process(
        features,
        lib_gc,
    )

    annotations = np.empty(len(mz_array), dtype=object)
    notes = np.empty(len(mz_array), dtype=object)
    candidates_all: list[list[dict] | None] = []

    if library_path is None:
        lib_time_array = lib_time_array * 60

    if shift == "auto":
        tol = 5e-6  # relative m/z tolerance
        mz = np.asarray(mz_array)
        rt = np.asarray(time_array)

        row1 = lib_gc[
            (lib_gc.Name == "p,p'-DDE") & (lib_gc.note == "mz1")
        ].iloc[0]
        mz1, rt1_ref = row1.mz, row1.time * 60

        dmz1 = np.abs((mz - mz1) / mz1)
        cand_idx = np.where(dmz1 <= tol)[0]

        if cand_idx.size == 0:
            print("No p,p'-DDE mz1 found in data, using shift = 0")
            shift = 0
        else:
            cand_shifts = rt[cand_idx] - rt1_ref
            base_i = int(np.argmin(dmz1[cand_idx]))
            shift = cand_shifts[base_i]
            confirmed = None
            confirmed_i = base_i

            def anchor_shift(mz_a, rt_a):
                dmz = np.abs((mz - mz_a) / mz_a)
                idx = np.where(dmz <= tol)[0]
                if idx.size == 0:
                    return None
                j = idx[int(np.argmin(dmz[idx]))]
                return rt[j] - rt_a

            def match_anchor(a_shift):
                if a_shift is None:
                    return None
                diffs = np.abs(cand_shifts - a_shift)
                hits = np.where(diffs <= time_range)[0]
                return int(hits[0]) if hits.size > 0 else None

            row_c13 = lib_gc[lib_gc.Name == "C13_pp_DDE "].iloc[0]
            c13_shift = anchor_shift(row_c13.mz, row_c13.time * 60)
            if c13_shift is None:
                print("C13_pp_DDE not found in data")
            else:
                k = match_anchor(c13_shift)
                if k is not None:
                    shift = cand_shifts[k]
                    confirmed = "C13"
                    confirmed_i = k
                    print(
                        "Shift chosen by p,p'-DDE mz1 candidate confirmed by C13_pp_DDE"
                    )
                else:
                    print(
                        "C13_pp_DDE found in data, but no p,p'-DDE mz1 candidate "
                        "matches its RT shift"
                    )

            row0 = lib_gc[
                (lib_gc.Name == "p,p'-DDE") & (lib_gc.note == "mz0")
            ].iloc[0]
            mz0_shift = anchor_shift(row0.mz, row0.time * 60)
            if mz0_shift is None:
                print("p,p'-DDE mz0 not found in data")
            else:
                if confirmed == "C13":
                    if abs(mz0_shift - cand_shifts[confirmed_i]) <= time_range:
                        print("Shift also consistent with p,p'-DDE mz0")
                    else:
                        print(
                            "p,p'-DDE mz0 shift not consistent with C13-based shift"
                        )
                else:
                    k = match_anchor(mz0_shift)
                    if k is not None:
                        shift = cand_shifts[k]
                        confirmed = "mz0"
                        confirmed_i = k
                        print(
                            "Shift chosen by p,p'-DDE mz1 candidate confirmed by "
                            "p,p'-DDE mz0"
                        )
                    else:
                        print(
                            "p,p'-DDE mz0 found in data, but no p,p'-DDE mz1 candidate "
                            "matches its RT shift"
                        )

            if confirmed is None:
                if cand_idx.size > 1:
                    print(
                        "Multiple p,p'-DDE mz1 candidates; using best m/z match "
                        "(no confirmation)"
                    )
                else:
                    print(
                        "Single p,p'-DDE mz1 candidate; using best m/z match"
                    )

            print("Shift = {} seconds based on p,p'-DDE".format(shift))

    time_array = time_array - float(shift)

    for i in tqdm(range(len(mz_array)),disable=not show_progress):
        dmz = mz_array[i] - lib_mz_array
        dt = time_array[i] - lib_time_array
        distances = dmz**2 + 1e-7 * (dt**2)

        rel_mz = np.abs(dmz) / lib_mz_array
        rel_time = np.abs(dt) / lib_time_array
        matched_indices = np.where(
            (rel_mz < mz_diff) & (rel_time < time_diff)
        )[0]

        if matched_indices.size == 0:
            annotations[i] = None
            notes[i] = None
            candidates_all.append(None)
            continue

        match_distances = distances[matched_indices]
        best_idx_pos = int(np.argmin(match_distances))
        best_idx = matched_indices[best_idx_pos]

        annotations[i] = lib_gc.iloc[best_idx]["Name"]
        notes[i] = lib_gc.iloc[best_idx]["note"]

        candidates: list[dict] = []
        for pos, idx in enumerate(matched_indices):
            candidates.append(
                {
                    "name": lib_gc.iloc[idx]["Name"],
                    "note": lib_gc.iloc[idx]["note"],
                    "ppm": float(rel_mz[idx] * 1e6),
                    "dist": float(match_distances[pos]),
                }
            )

        candidates_all.append(sorted(candidates, key=lambda c: c["dist"]))

    # Унификация имени колонки: 'annotation' вместо 'annotations' (пункт 9)
    features["annotation"] = annotations
    features["notes"] = notes
    features["candidates"] = candidates_all

    feat_nonnull = features.dropna(subset=["annotation"])
    feat_nonnull = feat_nonnull.sort_values(by=["annotation", rt_col])

    data_gc = feat_nonnull.reset_index().drop("index", axis=1)
    best_group_indices: list[int] = []

    for chemical in data_gc["annotation"].unique():
        chem_data = data_gc[data_gc["annotation"] == chemical]
        groups: list[tuple[list[int], bool]] = []

        i = 0
        while i < len(chem_data):
            group_indices = [chem_data.index[i]]
            has_m0 = "mz0" in chem_data.iloc[i]["notes"]

            j = i + 1
            while (
                j < len(chem_data)
                and abs(chem_data.iloc[i][rt_col] - chem_data.iloc[j][rt_col])
                <= time_range
            ):
                group_indices.append(chem_data.index[j])
                if "mz0" in chem_data.iloc[j]["notes"]:
                    has_m0 = True
                j += 1

            if len(group_indices) >= ngroup:
                groups.append((group_indices, has_m0))

            i = j

        if groups:
            if any(has_m0 for _, has_m0 in groups):
                groups = [grp for grp in groups if grp[1]]

            max_size = max(len(grp[0]) for grp in groups)
            groups = [grp for grp in groups if len(grp[0]) == max_size]

            for grp, _ in groups:
                best_group_indices.extend(grp)

    best_group_indices = sorted(set(best_group_indices))

    data_gc = (
        data_gc.loc[best_group_indices]
        .sort_values(by=["annotation", rt_col])
        .reset_index()
        .drop("index", axis=1)
    )

    total_candidates = sum(
        len(c) for c in data_gc["candidates"] if isinstance(c, list)
    )
    print(
        f"[GC] Annotated {len(data_gc)} features; unique chemicals: "
        f"{data_gc['annotation'].nunique()}; total candidate entries: {total_candidates}"
    )

    if save is not None:
        data_gc.to_csv(save, index=False)

    return data_gc
