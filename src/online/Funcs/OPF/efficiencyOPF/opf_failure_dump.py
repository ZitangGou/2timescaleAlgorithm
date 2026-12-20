#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实时 OPF（cplx / decoupled）失败或无可行解时落盘现场，便于复现与 IIS 分析。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import gurobipy as gp
import numpy as np
import pandas as pd


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return str(obj)


def params_to_dict(params: Any) -> dict:
    out: dict = {}
    for k, v in vars(params).items():
        try:
            json.dumps(v, default=lambda o: _json_safe(o))
            out[k] = v
        except (TypeError, ValueError):
            out[k] = str(v)
    return out


def dump_rt_failure_pack(
    dump_root: Path | str,
    run_tag: str,
    *,
    reason: str,
    current_t: int,
    stage: str,
    model: Optional[gp.Model],
    PV_Price: Optional[pd.DataFrame],
    pv_row_slice: Optional[tuple[int, int]],
    DFs_window: Optional[list],
    DFs_noStop_window: Optional[list],
    Ys_window: Optional[list],
    soc_tracked: Any = None,
    p_ins_track: Any = None,
    soc_0: Any = None,
    params: Any = None,
    extra_meta: Optional[dict] = None,
    aux_arrays: Optional[dict[str, np.ndarray]] = None,
) -> Path:
    """
    在 ``dump_root`` 下新建子目录，写入 meta/参数/PV 切片/DFs/Ys/Gurobi 模型文件等。

    ``run_tag`` 建议 ``realtime_cplx`` / ``realtime_decoupled``。
    """
    dump_root = Path(dump_root)
    dump_root.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = dump_root / f"{run_tag}_{stage}_t{current_t}_{ts}"
    out_dir.mkdir(parents=True)

    meta: dict[str, Any] = {
        "reason": reason,
        "current_t": int(current_t),
        "stage": stage,
        "run_tag": run_tag,
        "wall_ts": ts,
        "extra": extra_meta or {},
    }
    if model is not None:
        meta["gurobi_status"] = int(model.status)
        meta["gurobi_status_code"] = int(model.Status) if hasattr(model, "Status") else None
        meta["SolCount"] = int(model.SolCount)
        meta["IsMIP"] = bool(getattr(model, "IsMIP", False))
        try:
            meta["ObjBound"] = float(model.ObjBound)
        except (AttributeError, ValueError, TypeError):
            pass
        try:
            meta["ObjVal"] = float(model.ObjVal)
        except (AttributeError, ValueError, TypeError):
            pass

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(meta), f, indent=2, ensure_ascii=False)

    if params is not None:
        with open(out_dir / "params.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(params_to_dict(params)), f, indent=2, ensure_ascii=False)

    if PV_Price is not None and pv_row_slice is not None:
        lo, hi = pv_row_slice
        lo = max(0, int(lo))
        hi = min(len(PV_Price), int(hi))
        PV_Price.iloc[lo:hi].copy().reset_index(drop=True).to_csv(
            out_dir / "PV_Price_slice.csv", index=False
        )

    if soc_tracked is not None and hasattr(soc_tracked, "to_csv"):
        soc_tracked.to_csv(out_dir / "soc_tracked_window.csv", index=True)
    if p_ins_track is not None:
        if hasattr(p_ins_track, "to_csv"):
            p_ins_track.to_csv(out_dir / "p_ins_track_window.csv", index=True)
        else:
            np.savetxt(out_dir / "p_ins_track_window.csv", np.asarray(p_ins_track), delimiter=",")
    if soc_0 is not None:
        np.savetxt(out_dir / "soc_0.csv", np.asarray(soc_0).reshape(1, -1), delimiter=",")

    if DFs_window:
        dfd = out_dir / "DFs"
        dfd.mkdir(exist_ok=True)
        for i, df in enumerate(DFs_window):
            if df is not None and hasattr(df, "to_csv"):
                df.reset_index(drop=True).to_csv(dfd / f"DF_h{i}.csv", index=False)

    if DFs_noStop_window:
        dfd2 = out_dir / "DFs_noStop"
        dfd2.mkdir(exist_ok=True)
        for i, df in enumerate(DFs_noStop_window):
            if df is not None and hasattr(df, "to_csv"):
                df.reset_index(drop=True).to_csv(dfd2 / f"DFns_h{i}.csv", index=False)

    if Ys_window:
        ydir = out_dir / "Ys"
        ydir.mkdir(exist_ok=True)
        for i, ymat in enumerate(Ys_window):
            try:
                arr = np.asarray(ymat, dtype=float)
                np.save(ydir / f"Ys_h{i}.npy", arr)
            except Exception:
                with open(ydir / f"Ys_h{i}_str.txt", "w", encoding="utf-8") as f:
                    f.write(str(ymat))

    if aux_arrays:
        for name, arr in aux_arrays.items():
            try:
                np.savetxt(
                    out_dir / f"{name}.csv",
                    np.asarray(arr, dtype=float),
                    delimiter=",",
                )
            except Exception as e:
                (out_dir / f"{name}_save_error.txt").write_text(repr(e), encoding="utf-8")

    if model is not None:
        try:
            model.write(str(out_dir / "gurobi_model.lp"))
        except Exception as e:
            (out_dir / "gurobi_write_lp_error.txt").write_text(repr(e), encoding="utf-8")
        if int(model.status) == gp.GRB.INFEASIBLE:
            try:
                model.computeIIS()
                model.write(str(out_dir / "gurobi_model.ilp"))
                model.write(str(out_dir / "gurobi_model_iis.lp"))
            except Exception as e:
                (out_dir / "gurobi_iis_error.txt").write_text(repr(e), encoding="utf-8")

    (out_dir / "README.txt").write_text(
        "失败现场：meta.json 为原因与 Gurobi 状态；params.json 为 OPF 参数；"
        "PV_Price_slice 为窗口内电价/PV；DFs*/Ys 为对应时段；gurobi_model.lp / .ilp 为模型与 IIS。\n",
        encoding="utf-8",
    )
    return out_dir


def safe_dump_rt_failure_pack(*args: Any, **kwargs: Any) -> Optional[Path]:
    """包裹 ``dump_rt_failure_pack``，避免落盘失败中断主求解。"""
    try:
        p = dump_rt_failure_pack(*args, **kwargs)
        print(f"[opf_failure_dump] 已写入: {p}")
        return p
    except Exception as e:
        print(f"[opf_failure_dump] 落盘失败: {e}")
        return None
