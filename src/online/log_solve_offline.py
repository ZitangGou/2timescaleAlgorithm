#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 ``log_mixed`` 等流程写出的 ``offline_snapshot/`` 重解离线 OPF，风格对齐 ``log_mixed.py``。

**为何 LP 不一定够用**：不同 Gurobi 版本、授权或数值设置会导致 ``gp.read(.lp)`` 失败；
即便读入成功，大规模 MIQCP 仍可能内存不足或状态非最优。本脚本采用分层回退。

**--mode auto（默认）**
  1. 若存在 ``offline_org.lp``：只 ``compute_DFs``（供抽解后电压修补），**不算 Ys**；``gp.read`` → ``optimize`` → 抽 DataFrame 落盘。
  2. 失败再 ``compute_Ys`` 并 **退回** ``offline_OPF_efficiency_org`` + ``PV_Price_horizon.csv`` 全量重建（最稳、最耗时）。

**--mode lp**：只做步骤 1，失败则退出非零。

**--mode python**：跳过 LP，直接步骤 2。

用法示例::

    python log_solve_offline.py --snapshot-dir ./log_mixed/offline/offline_snapshot
    python log_solve_offline.py --snapshot-dir ./snap --out-dir ./log_mixed/offline_rerun1 --time-limit-hours 9
    python log_solve_offline.py --snapshot-dir ./snap --mode python
    python log_solve_offline.py --snapshot-dir ./log_mixed/offline/offline_snapshot \\
        --warm-start-from-mixed-realtime
    python log_solve_offline.py --snapshot-dir ./snap --warm-start-dir ./log_mixed/realtime_cplx
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gurobipy as gp

from MyProcess import Process
from Funcs.controlParams import Params
from Funcs.OPF.efficiencyOPF.offlineEfficiencyOPF import (
    apply_offline_solver_params_to_model,
    apply_offline_warm_start_from_cplx_trajectory,
    extract_offline_solution_from_model,
    offline_model_has_usable_solution,
    offline_OPF_efficiency_org,
)
from Funcs.utils.setup_logger import setup_logger

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", lambda x: "%.6f" % x)
np.set_printoptions(
    precision=4, suppress=True, threshold=80, edgeitems=10, linewidth=200
)

MANIFEST_NAME = "offline_snapshot_manifest.json"
LP_NAME = "offline_org.lp"
PV_HORIZON_NAME = "PV_Price_horizon.csv"

_WARM_CSV_NAMES = (
    ("vs.csv", "vs"),
    ("p_ins.csv", "p_ins"),
    ("SOCs.csv", "SOCs"),
    ("p_gs.csv", "p_gs"),
    ("p_bs.csv", "p_bs"),
    ("p_chs.csv", "p_chs"),
    ("p_dischs.csv", "p_dischs"),
    ("p_bras.csv", "p_bras"),
)


def resolve_warm_start_dir(
    snapshot_dir: Path,
    explicit: Path | None,
    use_mixed_sibling: bool,
    logger: logging.Logger,
) -> Path | None:
    """``explicit`` 优先；否则在 ``use_mixed_sibling`` 时尝试 ``<run_root>/realtime_cplx``（snapshot 在 ``.../offline/offline_snapshot``）。"""
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if p.is_dir():
            logger.info("warm_start 目录: %s（显式）", p)
            return p
        logger.warning("warm_start 目录不存在或不是目录: %s", p)
        return None
    if not use_mixed_sibling:
        return None
    run_root = snapshot_dir.parent.parent
    cand = (run_root / "realtime_cplx").resolve()
    if cand.is_dir():
        logger.info("warm_start 目录: %s（--warm-start-from-mixed-realtime）", cand)
        return cand
    logger.warning(
        "未找到兄弟目录 realtime_cplx: %s（若 snapshot 不在 log_mixed 的 offline/offline_snapshot 下请用 --warm-start-dir）",
        cand,
    )
    return None


def load_warm_start_trajectory(warm_dir: Path, logger: logging.Logger) -> dict:
    """读取与 ``save_opf_dict`` / realtime_cplx 一致的 CSV；优先根目录，缺则试 ``powerflow/``。"""
    out: dict = {}
    subdirs = [warm_dir, warm_dir / "powerflow"]
    for csv_name, key in _WARM_CSV_NAMES:
        path = None
        for d in subdirs:
            q = d / csv_name
            if q.is_file():
                path = q
                break
        if path is None:
            continue
        df = pd.read_csv(path, index_col=0)
        out[key] = df
        logger.info("warm_start 已读 %s (%d 行)", path.relative_to(warm_dir), len(df))
    return out


def save_opf_dict(data: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, df in data.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(out_dir / f"{key}.csv")


_OPF_CHECKPOINT_CSV_BASENAMES = frozenset(
    f"{k}.csv"
    for k in (
        "vs",
        "p_ins",
        "SOCs",
        "p_gs",
        "p_bs",
        "p_chs",
        "p_dischs",
        "p_bras",
    )
)
_OPF_FRAMES_PICKLE_NAME = "opf_frames.pkl"


def _unlink_if_exists(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)  # py3.8+: missing_ok
    except TypeError:
        if path.is_file():
            path.unlink()


def _remove_opf_checkpoint_csvs(out_dir: Path) -> None:
    for name in _OPF_CHECKPOINT_CSV_BASENAMES:
        _unlink_if_exists(out_dir / name)


def save_opf_dataframes_pickle(data: dict, pickle_path: Path) -> None:
    """
    将 ``data`` 中的 DataFrame 打成单文件 pickle（比逐表 ``to_csv`` 快得多），
    写入采用临时文件 + ``os.replace``，尽量避免写到一半进程被杀留下坏文件。
    """
    bundle = {k: v for k, v in data.items() if isinstance(v, pd.DataFrame)}
    pickle_path = Path(pickle_path)
    pickle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = pickle_path.with_name(pickle_path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, pickle_path)


def load_opf_dataframes_pickle(pickle_path: Path) -> dict:
    """与 :func:`save_opf_dataframes_pickle` 配对，读回 ``{key: DataFrame}``。"""
    with open(Path(pickle_path), "rb") as f:
        return pickle.load(f)


def save_opf_checkpoint_dir(
    out_dir: Path,
    data: dict,
    *,
    solve_info: dict | None = None,
    fmt: str = "pickle",
) -> None:
    """
    分段 / 中途 checkpoint 落盘。

    * ``pickle``（默认思路）：``opf_frames.pkl`` + ``solve_info.json``；并清理同目录下旧版
      ``vs.csv`` 等，避免与 pickle 混放误导复盘。
    * ``csv``：与 :func:`save_opf_dict` 相同；并删除旧的 ``opf_frames.pkl``。
    * ``both``：同时写 pickle 与 csv（最慢，兼容性最好）。
    """
    fmt_l = str(fmt).lower()
    if fmt_l not in ("pickle", "csv", "both"):
        raise ValueError("fmt 须为 pickle | csv | both，得到: {!r}".format(fmt))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if solve_info is not None:
        (out_dir / "solve_info.json").write_text(
            json.dumps(solve_info, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    if fmt_l in ("pickle", "both"):
        if fmt_l == "pickle":
            _remove_opf_checkpoint_csvs(out_dir)
        save_opf_dataframes_pickle(data, out_dir / _OPF_FRAMES_PICKLE_NAME)
    if fmt_l in ("csv", "both"):
        if fmt_l == "csv":
            _unlink_if_exists(out_dir / _OPF_FRAMES_PICKLE_NAME)
        save_opf_dict(data, out_dir)


def load_manifest(snapshot_dir: Path) -> dict:
    p = snapshot_dir / MANIFEST_NAME
    if not p.is_file():
        raise FileNotFoundError(f"缺少 manifest: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _coerce_param_value(key: str, value, template: Params):
    if not hasattr(template, key):
        return None
    ref = getattr(template, key)
    try:
        if isinstance(ref, dict) and isinstance(value, dict):
            return value
        if isinstance(ref, bool):
            if isinstance(value, bool):
                return value
            return str(value).lower() in ("true", "1", "yes")
        if isinstance(ref, int) and not isinstance(ref, bool):
            return int(float(value))
        if isinstance(ref, float):
            return float(value)
        if isinstance(ref, str):
            return str(value)
        return value
    except (TypeError, ValueError):
        return None


def params_from_manifest(manifest: dict, logger: logging.Logger) -> Params:
    """用 manifest 中的 ``params`` 覆盖默认 ``Params``；无法转换的项跳过并打日志。"""
    p = Params()
    tmpl = Params()
    raw = manifest.get("params")
    if not isinstance(raw, dict):
        logger.warning("manifest 中无有效 params 字典，使用默认 Params")
        raw = {}

    for k, v in raw.items():
        if not hasattr(p, k):
            continue
        coerced = _coerce_param_value(k, v, tmpl)
        if coerced is None and v is not None:
            logger.warning("params[%s]=%r 无法安全转换，跳过", k, v)
            continue
        if coerced is not None:
            setattr(p, k, coerced)

    ad = manifest.get("address_DF")
    if ad:
        p.address_DF = str(ad)

    oh = manifest.get("offline_horizon_param")
    if oh is not None:
        try:
            p.offline_horizon = int(oh)
        except (TypeError, ValueError):
            logger.warning("offline_horizon_param=%r 无效，保持 Params 内原值", oh)

    return p


def load_pv_horizon_csv(path: Path, logger: logging.Logger) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 PV 切片: {path}")
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(int)
    df.sort_index(inplace=True)
    logger.info("已读入 %s：%d 行", path.name, len(df))
    return df


def try_resolve_via_lp(
    snapshot_dir: Path,
    par: Params,
    prcs: Process,
    manifest: dict,
    log_path: Path,
    logger: logging.Logger,
    *,
    time_limit_sec: int,
    warm_start: dict | None,
) -> tuple[dict | None, gp.Model | None, str]:
    """成功返回 (result_dict, model)；失败返回 (None, None, reason)。调用方负责 dispose model。"""
    lp_path = snapshot_dir / LP_NAME
    if not lp_path.is_file():
        return None, None, f"无 {LP_NAME}"

    try:
        model = gp.read(str(lp_path))
    except gp.GurobiError as e:
        return None, None, f"GurobiError: {e}"
    except Exception as e:
        return None, None, f"gp.read 异常: {type(e).__name__}: {e}"

    try:
        apply_offline_solver_params_to_model(
            model, par, str(log_path), time_limit_sec=time_limit_sec
        )
        if warm_start:
            h = int(manifest["schedule_horizon"])
            st0 = int(manifest["schedule_start"])
            n_ws = apply_offline_warm_start_from_cplx_trajectory(
                model,
                warm_start,
                schedule_start=st0,
                horizon=h,
            )
            logger.info("LP 路径已设 Gurobi Start（warm_start）: %d 个变量", n_ws)
        model.optimize()
        st = model.Status
        logger.info("LP 路径 optimize 结束: Status=%s", st)

        if not offline_model_has_usable_solution(model):
            return None, model, f"无可取解 Status={st}"

        h = int(manifest["schedule_horizon"])
        st0 = int(manifest["schedule_start"])
        soc_0 = np.ones(par.nums_Tss) * 50
        result = extract_offline_solution_from_model(
            model,
            par,
            prcs.DFs,
            horizon=h,
            schedule_start=st0,
            soc_0=soc_0,
        )
        return result, model, ""
    except Exception as e:
        return None, model, f"LP 求解/抽解异常: {type(e).__name__}: {e}"


def resolve_via_python_rebuild(
    snapshot_dir: Path,
    par: Params,
    prcs: Process,
    manifest: dict,
    pv: pd.DataFrame,
    out_dir: Path,
    logger: logging.Logger,
    write_snapshot: bool,
    *,
    time_limit_sec: int,
    warm_start: dict | None,
) -> dict:
    st = int(manifest["schedule_start"])
    h = int(manifest["schedule_horizon"])
    in_pv = bool(manifest.get("in_PV", True))

    snap_out = str(out_dir / "offline_snapshot_rerun") if write_snapshot else ""
    if write_snapshot:
        (out_dir / "offline_snapshot_rerun").mkdir(parents=True, exist_ok=True)

    log_opf = out_dir / "offline_solve_rerun.log"
    logger.info("Python 重建路径: offline_OPF_efficiency_org → %s", log_opf)

    data = offline_OPF_efficiency_org(
        schedule_start=st,
        schedule_horizon=h,
        DFs=prcs.DFs,
        DFs_noStop=prcs.DFs_noStop,
        Ys=prcs.Ys,
        params=par,
        in_PV=in_pv,
        PV_Price=pv,
        plot=False,
        path=str(log_opf),
        snapshot_dir=snap_out or None,
        time_limit_sec=time_limit_sec,
        warm_start=warm_start,
    )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 offline_snapshot 鲁棒重解离线 OPF（LP 优先可关、失败回退全量重建）。"
    )
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        required=True,
        help="含 offline_org.lp、offline_snapshot_manifest.json、PV_Price_horizon.csv 的目录",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="结果输出目录；默认 <snapshot 的父目录>/offline_resolved",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("auto", "lp", "python"),
        default="auto",
        help="auto: 先 LP 再重建；lp: 仅 LP；python: 仅重建",
    )
    parser.add_argument(
        "--write-rerun-snapshot",
        action="store_true",
        help="Python 重建时是否再写一份 offline_snapshot_rerun（含新 LP）",
    )
    parser.add_argument(
        "--time-limit-hours",
        type=float,
        default=3.0,
        metavar="H",
        help="Gurobi TimeLimit（小时）；默认 3。例如 9 表示 32400 秒。",
    )
    parser.add_argument(
        "--warm-start-dir",
        type=str,
        default=None,
        help="realtime_cplx 风格目录（含 vs.csv、SOCs.csv 等）；与 manifest 的 schedule_start/horizon 按全局 H 索引对齐",
    )
    parser.add_argument(
        "--warm-start-from-mixed-realtime",
        action="store_true",
        help="若未指定 --warm-start-dir，则使用 <snapshot 父级的父级>/realtime_cplx（典型 log_mixed 布局）",
    )
    args = parser.parse_args()

    snapshot_dir = Path(args.snapshot_dir).expanduser().resolve()
    if not snapshot_dir.is_dir():
        print(f"错误: 不是目录: {snapshot_dir}", file=sys.stderr)
        sys.exit(2)

    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else snapshot_dir.parent / "offline_resolved"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(str(out_dir), log_name="offline_resolve.log")
    time_limit_sec = max(1, int(round(args.time_limit_hours * 3600.0)))
    logger.info("snapshot_dir=%s", snapshot_dir)
    logger.info("out_dir=%s", out_dir)
    logger.info("mode=%s", args.mode)
    logger.info(
        "Gurobi TimeLimit=%s s (%.4g h)",
        time_limit_sec,
        time_limit_sec / 3600.0,
    )

    manifest = load_manifest(snapshot_dir)
    par = params_from_manifest(manifest, logger)
    pv = load_pv_horizon_csv(snapshot_dir / PV_HORIZON_NAME, logger)

    warm_dir = resolve_warm_start_dir(
        snapshot_dir,
        Path(args.warm_start_dir) if args.warm_start_dir else None,
        args.warm_start_from_mixed_realtime,
        logger,
    )
    warm_start = load_warm_start_trajectory(warm_dir, logger) if warm_dir else None
    if warm_start is not None and not warm_start:
        logger.warning("warm_start 目录中未找到 vs/SOCs 等 CSV，跳过 Start")
        warm_start = None
    if warm_start:
        logger.info(
            "将对离线/LP 模型设置 warm_start（键: %s）",
            ", ".join(sorted(warm_start.keys())),
        )

    st = int(manifest["schedule_start"])
    h = int(manifest["schedule_horizon"])
    if par.offline_horizon != h:
        logger.info(
            "将 par.offline_horizon 对齐为 manifest schedule_horizon=%d（原 %d）",
            h,
            par.offline_horizon,
        )
        par.offline_horizon = h

    need_idx = list(range(st, st + h))
    missing = [i for i in need_idx if i not in pv.index]
    if missing[:5]:
        logger.warning("PV 索引缺 %d 个时刻（示例）: %s", len(missing), missing[:5])

    prcs = Process(par)
    logger.info("compute_DFs（牵引 CSV: %s；抽解仅需 DFs，Ys 仅在 Python 重建前计算）", prcs.params.address_DF)
    prcs.compute_DFs()

    resolved_by = ""
    model: gp.Model | None = None
    data: dict | None = None
    ys_computed = False

    if args.mode == "python":
        logger.info("compute_Ys（供 offline_OPF_efficiency_org 建模）")
        prcs.compute_Ys()
        ys_computed = True
        data = resolve_via_python_rebuild(
            snapshot_dir,
            par,
            prcs,
            manifest,
            pv,
            out_dir,
            logger,
            write_snapshot=args.write_rerun_snapshot,
            time_limit_sec=time_limit_sec,
            warm_start=warm_start,
        )
        resolved_by = "python_rebuild"
    else:
        if args.mode in ("auto", "lp"):
            lp_log = out_dir / "offline_lp_rerun.log"
            data, model, err = try_resolve_via_lp(
                snapshot_dir,
                par,
                prcs,
                manifest,
                lp_log,
                logger,
                time_limit_sec=time_limit_sec,
                warm_start=warm_start,
            )
            if data is not None:
                resolved_by = "lp"
                logger.info("LP 路径成功，已得到解向量（未执行 compute_Ys）")
            else:
                logger.warning("LP 路径未成功: %s", err)
                if model is not None:
                    try:
                        model.dispose()
                    except gp.GurobiError:
                        pass
                    model = None
                if args.mode == "lp":
                    logger.error("--mode lp 且 LP 失败，退出")
                    sys.exit(1)

        if data is None:
            logger.info("compute_Ys 后改用 Python 全量重建 offline_OPF_efficiency_org")
            prcs.compute_Ys()
            ys_computed = True
            data = resolve_via_python_rebuild(
                snapshot_dir,
                par,
                prcs,
                manifest,
                pv,
                out_dir,
                logger,
                write_snapshot=args.write_rerun_snapshot,
                time_limit_sec=time_limit_sec,
                warm_start=warm_start,
            )
            resolved_by = "python_rebuild"

    assert data is not None

    save_opf_dict(data, out_dir)
    ax = data["SOCs"].plot(figsize=(15, 2), title=f"Offline SOC (resolved_by={resolved_by})")
    ax.figure.savefig(out_dir / "offline_soc.pdf")
    plt.close(ax.figure)

    if model is not None:
        try:
            obj = float(model.ObjVal) if model.SolCount > 0 else None
        except (AttributeError, ValueError, gp.GurobiError):
            obj = None
        meta = {
            "resolved_by": resolved_by,
            "gurobi_status": int(model.Status),
            "objVal": obj,
        }
        try:
            model.dispose()
        except gp.GurobiError:
            pass
    else:
        meta = {"resolved_by": resolved_by, "gurobi_status": None, "objVal": None}

    meta["snapshot_dir"] = str(snapshot_dir)
    meta["out_dir"] = str(out_dir)
    meta["schedule_start"] = st
    meta["schedule_horizon"] = h
    meta["time_limit_hours"] = args.time_limit_hours
    meta["time_limit_sec"] = time_limit_sec
    meta["compute_Ys_called"] = ys_computed
    meta["warm_start_dir"] = str(warm_dir) if warm_dir else None
    meta["warm_start_keys"] = sorted(warm_start.keys()) if warm_start else []
    (out_dir / "offline_resolve_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("完成。结果 CSV 在 %s，元数据 offline_resolve_meta.json", out_dir)


if __name__ == "__main__":
    main()
