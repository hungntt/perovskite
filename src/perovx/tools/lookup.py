"""DFT lookup in the frozen dataset (Emery & Wolverton 2017). Numbers are returned exactly as stored."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from pydantic import BaseModel

from perovx.models.router import normalise_key


class OrderDFT(BaseModel):
    A: str
    B: str
    has_label: bool
    dhf: float | None = None                 # DFT formation energy, eV/atom
    assignment: str | None = None            # lower | higher | single
    ehull_ref: float | None = None           # Emery's "Stability", REFERENCE ONLY, never predicted or inferred


class DFTLookup(BaseModel):
    composition_key: str
    in_dataset: bool                         # at least one order has a DFT value
    orders: list[OrderDFT]
    in_literature: bool | None = None        # flagged as experimentally known in the dataset
    ehull_is_reference_only: bool = True
    statement_en: str


@lru_cache(maxsize=1)
def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    from perovx.data.build import load_dataset, load_grid

    return load_dataset(), load_grid()


def lookup_dft(composition_key: str) -> DFTLookup:
    key = normalise_key(composition_key)
    ds, grid = _tables()
    g = grid[grid["composition_key"] == key]
    d = ds[ds["composition_key"] == key].set_index("entry_id")
    orders = []
    for r in g.itertuples():
        if r.entry_id in d.index:
            row = d.loc[r.entry_id]
            orders.append(OrderDFT(A=r.A, B=r.B, has_label=True, dhf=float(row["dhf"]), assignment=str(row["assignment"]),
                                   ehull_ref=None if pd.isna(row["ehull_ref"]) else float(row["ehull_ref"])))
        else:
            orders.append(OrderDFT(A=r.A, B=r.B, has_label=False))
    in_ds = any(o.has_label for o in orders)
    lit = bool(d["in_literature"].any()) if in_ds else None
    if in_ds:
        def body(unit):
            return "; ".join(f"{o.A}{o.B}O3 (A={o.A}, B={o.B}): {o.dhf:.3f} {unit}" for o in orders if o.has_label)

        missing = [f"{o.A}{o.B}O3" for o in orders if not o.has_label]
        en = f"DFT \u0394Hf (Emery & Wolverton 2017): {body('eV/atom')}." + (f" No DFT value in the dataset for {', '.join(missing)}." if missing else "")
    else:
        en = "No DFT value in the dataset for this composition."
    return DFTLookup(composition_key=key, in_dataset=in_ds, orders=orders, in_literature=lit, statement_en=en)
