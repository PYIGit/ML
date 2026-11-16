"""4-5 데이터 분할: 후보별 덩어리의 부품 수와 불량 수, 분할 표. 설계: DOCS/04_PROBLEM/4-5_DATA_SPLIT.md

입력: DATA/interim/problem/pre_l3_pairs.parquet, DATA/interim/eda/station_time_train.parquet
출력: DATA/interim/problem/ (Git 무시)
  split_candidates.csv, split.parquet, q4_5_summary.json

단계(순서대로): candidates -> write -> verify
사용: .venv/bin/python scripts/problem_4_5_split.py <stage|all>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ml.data.split import count_groups_across, group_random_split, time_split

EDA = Path("DATA/interim/eda")
OUT = Path("DATA/interim/problem")
PRE_L3_LINES = [0, 1, 2]
SEED = 20261116
NAMES = ["train", "valid", "final"]  # 학습용, 검증용, 최종 평가용
RATIOS = {"70_15_15": [0.70, 0.15, 0.15], "60_20_20": [0.60, 0.20, 0.20]}
# 컨펌 #2, #3에서 정한 것 (2026-11-16): 시간 순서, 70 : 15 : 15
CHOSEN_BASIS: str | None = "time"       # "time" 또는 "random"
CHOSEN_RATIO: str | None = "70_15_15"   # RATIOS의 키


def update_summary(key: str, value: dict) -> None:
    p = OUT / "q4_5_summary.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur[key] = value
    p.write_text(json.dumps(cur, indent=2, ensure_ascii=False))


def load_targets() -> pl.DataFrame:
    """예측 대상 부품: Id, Response, 짝이 있는지, 짝의 묶음 번호, L3에 들어가기 직전의 시각."""
    d = pl.read_parquet(OUT / "pre_l3_pairs.parquet", columns=["Id", "Response", "has_pre_l3", "pair_c", "pair_group"])
    names = pq.ParquetFile(EDA / "station_time_train.parquet").schema_arrow.names
    cols = [c for c in names if c != "Id" and int(c[1]) in PRE_L3_LINES and c.endswith("_tmax")]
    t = pl.read_parquet(EDA / "station_time_train.parquet", columns=["Id"] + cols)
    assert (t["Id"] == d["Id"]).all()
    d = d.with_columns(t.select(pl.max_horizontal(cols).cast(pl.Float64).alias("t_pre_l3")))
    d = d.filter(pl.col("has_pre_l3"))
    assert d["t_pre_l3"].null_count() == 0, "예측 대상인데 L0 ~ L2의 시각이 없는 부품이 있다"
    return d


def assign(d: pl.DataFrame, basis: str, fractions: list[float]) -> np.ndarray:
    if basis == "time":
        return time_split(d["t_pre_l3"].to_numpy(), fractions)
    if basis == "random":
        return group_random_split(d["pair_group"].fill_null(-1).to_numpy(), fractions, SEED)
    if basis == "random_per_part":  # 비교용: 짝을 묶지 않는다
        return group_random_split(np.full(d.height, -1), fractions, SEED)
    raise ValueError(basis)


def stage_candidates() -> None:
    d = load_targets()
    groups = d["pair_group"].fill_null(-1).to_numpy()
    rows, across = [], {}
    for basis in ("time", "random", "random_per_part"):
        for rname, fr in RATIOS.items():
            s = assign(d, basis, fr)
            across[f"{basis}_{rname}"] = count_groups_across(groups, s)
            x = d.with_columns(pl.Series("split", s))
            for r in (x.group_by("split").agg(pl.len().alias("n"), pl.col("Response").sum().alias("k"),
                                              pl.col("pair_c").mean().alias("pair_share"),
                                              pl.col("Response").filter(pl.col("pair_c")).sum().alias("k_pair"),
                                              pl.col("t_pre_l3").min().alias("t_min"), pl.col("t_pre_l3").max().alias("t_max"))
                      .sort("split").to_dicts()):
                rows.append({"basis": basis, "ratio": rname, "split": NAMES[r["split"]], "n": r["n"],
                             "share": r["n"] / d.height, "k": r["k"], "rate": r["k"] / r["n"],
                             "pair_share": r["pair_share"], "k_pair_share": r["k_pair"] / r["k"],
                             "t_min": r["t_min"], "t_max": r["t_max"]})
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "split_candidates.csv")
    n_groups_multi = int((np.bincount(groups[groups >= 0]) >= 2).sum())
    res = {"n_targets": d.height, "n_defects": int(d["Response"].sum()),
           "pair_groups_with_2plus_train_parts": n_groups_multi, "groups_across_splits": across}
    update_summary("candidates", res)
    with pl.Config(tbl_rows=50, tbl_cols=12, float_precision=4):
        print(out)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def stage_write() -> None:
    if CHOSEN_BASIS is None or CHOSEN_RATIO is None:
        raise SystemExit("컨펌 #2, #3이 정해지지 않았다. CHOSEN_BASIS, CHOSEN_RATIO를 채운다")
    d = load_targets()
    s = assign(d, CHOSEN_BASIS, RATIOS[CHOSEN_RATIO])
    out = d.select("Id").with_columns(pl.Series("split", np.array(NAMES)[s]))
    out.write_parquet(OUT / "split.parquet")
    update_summary("write", {"basis": CHOSEN_BASIS, "ratio": CHOSEN_RATIO, "seed": SEED, "rows": out.height,
                             "sha256": hashlib.sha256(out.write_csv().encode()).hexdigest()})
    print(out.group_by("split").len().sort("split"))


def stage_verify() -> None:
    d = load_targets()
    sp = pl.read_parquet(OUT / "split.parquet")
    assert sp.height == d.height == 1_180_636 and sp["Id"].n_unique() == sp.height
    x = d.join(sp, on="Id")
    assert x.height == d.height and int(x["Response"].sum()) == 6_847
    assert set(sp["split"].unique().to_list()) == set(NAMES)
    across = count_groups_across(x["pair_group"].fill_null(-1).to_numpy(),
                                 x["split"].replace_strict({n: i for i, n in enumerate(NAMES)}, return_dtype=pl.Int64).to_numpy())
    assert across == 0
    # 다시 만들어도 같은 표가 나오는가
    s = assign(d, CHOSEN_BASIS, RATIOS[CHOSEN_RATIO])
    again = d.select("Id").with_columns(pl.Series("split", np.array(NAMES)[s]))
    assert again.equals(sp)
    res = {"rows": sp.height, "defects": int(x["Response"].sum()), "groups_across": across, "reproducible": True}
    update_summary("verify", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


STAGES = {"candidates": stage_candidates, "write": stage_write, "verify": stage_verify}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (STAGES if which == "all" else [which]):
        print(f"== {name}", flush=True)
        STAGES[name]()
