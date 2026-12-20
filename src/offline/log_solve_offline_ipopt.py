#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 ``offline_snapshot/``（含 manifest、``PV_Price_horizon.csv``）重解离线 OPF，风格对齐 ``log_solve_offline.py``，
求解器为 **IPOPT（Pyomo）**。

与 Gurobi 版 ``log_solve_offline.py`` 的差异：
  * **无读 LP 路径**：IPOPT 不消费 ``offline_org.lp``；快照里若已有 ``offline_org.nl``，可作命令行
    ``ipopt offline_org.nl`` 重解；本脚本为生成与原版一致的 CSV，采用 **manifest + PV + DFs/Ys 全量重建**。
  * 默认输出目录为 **``<snapshot-dir>/offline_resolve_ipopt``**。
  * **默认**用 **``<snapshot 父级的父级>/realtime_cplx``** 的实时 OPF 结果构造初值（电压、互斥充放、p_g/p_in、SOC 前推），
    见 ``build_offline_ipopt_warm_start_from_realtime_cplx``；可用 ``--warm-start-dir`` 指定其它 realtime 目录，
    ``--no-offline-realtime-warm-start`` 关闭。
  * 分段 checkpoint（``--checkpoint-iter-chunk``）默认将轨迹写入 ``opf_frames.pkl``（单文件，比多套 CSV 快得多）；
    需要与旧流程一致的逐表 CSV 时加 ``--checkpoint-save-format csv`` 或 ``both``。

依赖：``pip install pyomo``、系统 ``ipopt`` 可执行文件。

用法示例::

    python log_solve_offline_ipopt.py --snapshot-dir ./log_mixed_2h_ipopt/offline/offline_snapshot
    python log_solve_offline_ipopt.py --snapshot-dir ./snap --out-dir /tmp/out_ipopt --time-limit-hours 24
    python log_solve_offline_ipopt.py --warm-start-dir ./other_run/realtime_cplx
    python log_solve_offline_ipopt.py --no-offline-realtime-warm-start
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import socket
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from MyProcess import Process
from Funcs.controlParams import Params
from Funcs.OPF.efficiencyOPF.offlineEfficiencyOPF_ipopt import (
    DEFAULT_IPOPT_MAX_ITER,
    build_offline_ipopt_warm_start_from_realtime_cplx,
    offline_OPF_efficiency_ipopt,
)
from Funcs.utils.setup_logger import setup_logger

from log_solve_offline import (
    PV_HORIZON_NAME,
    load_manifest,
    load_pv_horizon_csv,
    params_from_manifest,
    save_opf_checkpoint_dir,
    save_opf_dict,
)

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", lambda x: "%.6f" % x)
np.set_printoptions(
    precision=4, suppress=True, threshold=80, edgeitems=10, linewidth=200
)

NL_NAME = "offline_org.nl"


def _float_or_nan(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _breakthrough_key(info: dict, constr_tol: float, dual_tol: float):
    """
    生成“突破”比较键（越大越好）：
    1) tier：是否同时满足残差阈值 / 是否 acceptable
    2) residual_score：max(inf_pr/constr_tol, inf_du/dual_tol) 取负，越接近可行越大
    3) objective：取负，目标越小越大
    """
    inf_pr = _float_or_nan(info.get("inf_pr"))
    inf_du = _float_or_nan(info.get("inf_du"))
    acceptable = bool(info.get("acceptable", False))
    if np.isfinite(inf_pr) and np.isfinite(inf_du):
        feasible_by_tol = (inf_pr <= float(constr_tol)) and (inf_du <= float(dual_tol))
    else:
        feasible_by_tol = False
    tier = 2 if feasible_by_tol else (1 if acceptable else 0)
    if np.isfinite(inf_pr) and np.isfinite(inf_du) and constr_tol > 0 and dual_tol > 0:
        residual_score = -max(inf_pr / constr_tol, inf_du / dual_tol)
    else:
        residual_score = -float("inf")
    obj = _float_or_nan(info.get("objective_value", info.get("objective_from_log")))
    obj_score = -obj if np.isfinite(obj) else -float("inf")
    return (tier, residual_score, obj_score)


def _collect_objective_weights(par: Params) -> dict:
    keys = (
        "realTime_weight_p_in",
        "realTime_weight_L1",
        "realTime_weight_brake",
        "realTime_weight_track",
        "realTime_weight_pin_quad",
    )
    out = {}
    for k in keys:
        if hasattr(par, k):
            out[k] = _float_or_nan(getattr(par, k))
    return out


def resolve_via_ipopt_rebuild(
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
    ipopt_max_iter: int,
    ipopt_options: dict,
    snapshot_write_nl: bool,
    allow_suboptimal_extract: bool = False,
    solve_logfile_append: bool = False,
) -> dict:
    st = int(manifest["schedule_start"])
    h = int(manifest["schedule_horizon"])
    in_pv = bool(manifest.get("in_PV", True))

    snap_out = str(out_dir / "offline_snapshot_rerun") if write_snapshot else ""
    if write_snapshot:
        (out_dir / "offline_snapshot_rerun").mkdir(parents=True, exist_ok=True)

    log_opf = out_dir / "offline_ipopt_rerun.log"
    logger.info("IPOPT 重建路径: offline_OPF_efficiency_ipopt → %s", log_opf)

    return offline_OPF_efficiency_ipopt(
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
        ipopt_max_iter=int(ipopt_max_iter),
        ipopt_options=ipopt_options,
        snapshot_write_nl=bool(snapshot_write_nl),
        allow_suboptimal_extract=bool(allow_suboptimal_extract),
        solve_logfile_append=bool(solve_logfile_append),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 offline_snapshot 用 IPOPT（Pyomo）重解离线 OPF；默认用 realtime_cplx 构造初值。"
    )
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        required=True,
        help="含 offline_snapshot_manifest.json、PV_Price_horizon.csv 的目录",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="结果输出目录；默认 <snapshot-dir>/offline_resolve_ipopt",
    )
    parser.add_argument(
        "--write-rerun-snapshot",
        action="store_true",
        help="是否在 out_dir 下再写 offline_snapshot_rerun（含 manifest、PV、默认还有 offline_org.nl）",
    )
    parser.add_argument(
        "--no-rerun-snapshot-nl",
        action="store_true",
        help="与 --write-rerun-snapshot 联用时，不在 rerun 快照目录写 offline_org.nl",
    )
    parser.add_argument(
        "--time-limit-hours",
        type=float,
        default=3.0,
        metavar="H",
        help="IPOPT max_cpu_time（小时）；默认 3",
    )
    parser.add_argument(
        "--ipopt-max-iter",
        type=int,
        default=DEFAULT_IPOPT_MAX_ITER,
        metavar="N",
        help="IPOPT max_iter，默认 %(default)s",
    )
    parser.add_argument(
        "--ipopt-tol",
        type=float,
        # 用户决定 2026-09-24：一律 IPOPT 出厂默认容差（tol 1e-8）
        default=1e-8,
        help="IPOPT tol（终止阈值，默认 1e-3；大规模可适当放宽）。",
    )
    parser.add_argument(
        "--ipopt-acceptable-tol",
        type=float,
        default=1e-6,
        help="IPOPT acceptable_tol（用户决定 2026-09-23：一律用 IPOPT 出厂默认 1e-6）。",
    )
    parser.add_argument(
        "--ipopt-constr-viol-tol",
        type=float,
        default=1e-4,
        help="IPOPT constr_viol_tol（用户决定 2026-09-23：一律用 IPOPT 出厂默认 1e-4）。",
    )
    parser.add_argument(
        "--ipopt-dual-inf-tol",
        type=float,
        default=1.0,
        help="IPOPT dual_inf_tol（默认 1.0）。",
    )
    parser.add_argument(
        "--ipopt-mu-target",
        type=float,
        default=None,
        help="IPOPT mu_target；测试用 3e-4（之前选出的最优 μ）。",
    )
    parser.add_argument(
        "--ipopt-mu-init",
        type=float,
        default=None,
        help="IPOPT mu_init；不设则用 IPOPT 默认。",
    )
    parser.add_argument(
        "--warm-start-dir",
        type=str,
        default=None,
        help="用于构造初值的 realtime OPF 目录（含 vs.csv、p_bs.csv 等）；默认 <snapshot 父级的父级>/realtime_cplx",
    )
    parser.add_argument(
        "--no-offline-realtime-warm-start",
        action="store_true",
        help="不使用 realtime 轨迹构造初值",
    )
    parser.add_argument(
        "--ys-cache-file",
        type=str,
        default=None,
        help="导纳矩阵缓存文件（.npy）；默认 <snapshot-dir>/cached_process_Ys.npy",
    )
    parser.add_argument(
        "--no-ys-cache",
        action="store_true",
        help="禁用 Ys 缓存（每次都 compute_Ys）",
    )
    parser.add_argument(
        "--checkpoint-iter-chunk",
        type=int,
        default=0,
        metavar="N",
        help=">0 时按 N 迭代/段分段求解，并在每段结束落盘 checkpoint（支持中断续跑）",
    )
    parser.add_argument(
        "--allow-suboptimal-checkpoint",
        action="store_true",
        help="分段模式下允许提取非最优中间点并写 checkpoint",
    )
    parser.add_argument(
        "--checkpoint-save-format",
        type=str,
        choices=("pickle", "csv", "both"),
        default="pickle",
        metavar="FMT",
        help="分段 checkpoint 落盘格式：pickle=单文件 opf_frames.pkl（快，默认）；"
        "csv=与历史一致的逐表 CSV；both=二者都写（最慢、最易复盘）",
    )
    args = parser.parse_args()

    snapshot_dir = Path(args.snapshot_dir).expanduser().resolve()
    if not snapshot_dir.is_dir():
        print(f"错误: 不是目录: {snapshot_dir}", file=sys.stderr)
        sys.exit(2)

    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else snapshot_dir / "offline_resolve_ipopt"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(str(out_dir), log_name="offline_resolve_ipopt.log")
    time_limit_sec = max(1, int(round(args.time_limit_hours * 3600.0)))
    cmdline = " ".join(shlex.quote(x) for x in sys.argv)
    run_utc = datetime.now(timezone.utc).isoformat()
    logger.info("snapshot_dir=%s", snapshot_dir)
    logger.info("out_dir=%s", out_dir)
    logger.info("run_cmdline=%s", cmdline)
    logger.info("host=%s cwd=%s utc=%s", socket.gethostname(), os.getcwd(), run_utc)
    logger.info(
        "IPOPT max_cpu_time=%s s (%.4g h), max_iter=%s",
        time_limit_sec,
        time_limit_sec / 3600.0,
        args.ipopt_max_iter,
    )
    nl_path = snapshot_dir / NL_NAME
    if nl_path.is_file():
        logger.info("快照内存在 %s（可用 ipopt 命令行单独重解）", NL_NAME)
    else:
        logger.info("快照内无 %s（不影响本脚本：将全量重建模型）", NL_NAME)

    manifest = load_manifest(snapshot_dir)
    par = params_from_manifest(manifest, logger)
    pv = load_pv_horizon_csv(snapshot_dir / PV_HORIZON_NAME, logger)
    objective_weights = _collect_objective_weights(par)
    logger.info("objective_weights=%s", objective_weights)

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
    logger.info("compute_DFs / compute_Ys（IPOPT 重建需要 Ys）| 牵引: %s", prcs.params.address_DF)
    prcs.compute_DFs()
    ys_cache = (
        Path(args.ys_cache_file).expanduser().resolve()
        if args.ys_cache_file
        else (snapshot_dir / "cached_process_Ys.npy").resolve()
    )
    ys_loaded = False
    if not args.no_ys_cache:
        try:
            ys_loaded = prcs.try_load_Ys_npy(str(ys_cache))
            if ys_loaded:
                logger.info("Ys 已从缓存加载: %s", ys_cache)
        except Exception as e:
            logger.warning("Ys 缓存加载失败（将重算）: %s | err=%s", ys_cache, e)
    if not ys_loaded:
        prcs.compute_Ys()
        if not args.no_ys_cache:
            try:
                prcs.save_Ys_npy(str(ys_cache))
                logger.info("Ys 已写入缓存: %s", ys_cache)
            except Exception as e:
                logger.warning("Ys 缓存写入失败: %s | err=%s", ys_cache, e)

    warm_start = None
    warm_rt_dir_str = None
    warm_built = False
    if not args.no_offline_realtime_warm_start:
        rt_dir = (
            Path(args.warm_start_dir).expanduser().resolve()
            if args.warm_start_dir
            else (snapshot_dir.parent.parent / "realtime_cplx").resolve()
        )
        warm_rt_dir_str = str(rt_dir)
        if rt_dir.is_dir():
            dfs_win = prcs.DFs_noStop[st : st + h]
            warm_start = build_offline_ipopt_warm_start_from_realtime_cplx(
                rt_dir,
                schedule_start=st,
                horizon=h,
                PV_Price=pv,
                DFs_noStop_window=dfs_win,
                params=par,
                logger=logger,
            )
            warm_built = warm_start is not None
            if not warm_built:
                logger.warning("未能从 %s 构造初值，IPOPT 用默认初值", rt_dir)
        else:
            logger.warning("realtime 目录不存在: %s，跳过初值", rt_dir)
            warm_rt_dir_str = None
    else:
        logger.info("已禁用 realtime 初值（--no-offline-realtime-warm-start）")

    rerun_nl = not bool(args.no_rerun_snapshot_nl)
    ipopt_opts = {
        "tol": float(args.ipopt_tol),
        "acceptable_tol": float(args.ipopt_acceptable_tol),
        "constr_viol_tol": float(args.ipopt_constr_viol_tol),
        "dual_inf_tol": float(args.ipopt_dual_inf_tol),
    }
    if args.ipopt_mu_target is not None:
        ipopt_opts["mu_target"] = float(args.ipopt_mu_target)
    if args.ipopt_mu_init is not None:
        ipopt_opts["mu_init"] = float(args.ipopt_mu_init)
    ckpt_chunk = int(args.checkpoint_iter_chunk)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data = None
    resolved_by = "ipopt_rebuild"
    if ckpt_chunk > 0:
        resolved_by = "ipopt_rebuild_chunked"
        logger.info(
            "启用分段 checkpoint: chunk_iter=%d, total_iter_budget=%d, allow_suboptimal=%s, save_format=%s",
            ckpt_chunk,
            int(args.ipopt_max_iter),
            bool(args.allow_suboptimal_checkpoint),
            str(args.checkpoint_save_format),
        )
        iter_budget = int(args.ipopt_max_iter)
        done = 0
        seg = 0
        warm_seg = warm_start
        best_info = None
        ck_fmt = str(args.checkpoint_save_format)
        while done < iter_budget:
            seg += 1
            this_iter = min(ckpt_chunk, iter_budget - done)
            logger.info(
                "分段求解 seg=%d, iter_chunk=%d, iter_done=%d/%d",
                seg,
                this_iter,
                done,
                iter_budget,
            )
            data = resolve_via_ipopt_rebuild(
                par,
                prcs,
                manifest,
                pv,
                out_dir,
                logger,
                write_snapshot=False,
                time_limit_sec=time_limit_sec,
                warm_start=warm_seg,
                ipopt_max_iter=int(this_iter),
                ipopt_options=ipopt_opts,
                snapshot_write_nl=False,
                allow_suboptimal_extract=bool(args.allow_suboptimal_checkpoint),
                solve_logfile_append=True,
            )
            done += this_iter
            info = data.get("_solve_info", {}) if isinstance(data, dict) else {}
            # 每段都保存（可回溯）
            seg_dir = ckpt_dir / f"seg_{seg:04d}_iter_{done:08d}"
            save_opf_checkpoint_dir(
                seg_dir, data, solve_info=info, fmt=ck_fmt
            )

            # latest：不再整目录 rmtree（大量小文件很慢），就地覆盖 pickle/csv
            latest_dir = ckpt_dir / "latest"
            save_opf_checkpoint_dir(
                latest_dir, data, solve_info=info, fmt=ck_fmt
            )
            k_new = _breakthrough_key(
                info,
                constr_tol=float(args.ipopt_constr_viol_tol),
                dual_tol=float(args.ipopt_dual_inf_tol),
            )
            k_old = (
                _breakthrough_key(
                    best_info,
                    constr_tol=float(args.ipopt_constr_viol_tol),
                    dual_tol=float(args.ipopt_dual_inf_tol),
                )
                if isinstance(best_info, dict)
                else None
            )
            if (k_old is None) or (k_new > k_old):
                prev_best = dict(best_info) if isinstance(best_info, dict) else None
                best_info = dict(info)
                best_dir = ckpt_dir / "best_so_far"
                save_opf_checkpoint_dir(
                    best_dir, data, solve_info=info, fmt=ck_fmt
                )
                logger.info(
                    "突破: seg=%d key=%s, obj=%s, inf_pr=%s, inf_du=%s",
                    seg,
                    k_new,
                    info.get("objective_value", info.get("objective_from_log")),
                    info.get("inf_pr"),
                    info.get("inf_du"),
                )
                # 巨大突破：单独留档（不覆盖）
                huge = False
                if k_old is None:
                    huge = True
                else:
                    obj_new = _float_or_nan(info.get("objective_value", info.get("objective_from_log")))
                    obj_old = _float_or_nan(prev_best.get("objective_value", prev_best.get("objective_from_log")))
                    inf_pr_new = _float_or_nan(info.get("inf_pr"))
                    inf_pr_old = _float_or_nan(prev_best.get("inf_pr"))
                    inf_du_new = _float_or_nan(info.get("inf_du"))
                    inf_du_old = _float_or_nan(prev_best.get("inf_du"))
                    tier_jump = (k_new[0] - k_old[0]) >= 1
                    obj_drop_big = np.isfinite(obj_new) and np.isfinite(obj_old) and (obj_old - obj_new >= 2e4)
                    res_big = (
                        np.isfinite(inf_pr_new)
                        and np.isfinite(inf_pr_old)
                        and np.isfinite(inf_du_new)
                        and np.isfinite(inf_du_old)
                        and (inf_pr_new <= 0.6 * inf_pr_old)
                        and (inf_du_new <= 0.6 * inf_du_old)
                    )
                    huge = bool(tier_jump or (obj_drop_big and res_big))
                if huge:
                    huge_root = ckpt_dir / "huge_breakthroughs"
                    huge_root.mkdir(parents=True, exist_ok=True)
                    huge_dir = huge_root / f"seg_{seg:04d}_iter_{done:08d}"
                    save_opf_checkpoint_dir(
                        huge_dir, data, solve_info=info, fmt=ck_fmt
                    )
                    logger.info("巨大突破已留档: %s", huge_dir)
            warm_seg = data
            tc = str(info.get("termination_condition", ""))
            if str(info.get("acceptable", False)).lower() == "true" and tc in (
                "optimal",
                "locallyOptimal",
                "feasible",
            ):
                logger.info("分段求解提前结束: seg=%d termination=%s", seg, tc)
                break
    else:
        data = resolve_via_ipopt_rebuild(
            par,
            prcs,
            manifest,
            pv,
            out_dir,
            logger,
            write_snapshot=args.write_rerun_snapshot,
            time_limit_sec=time_limit_sec,
            warm_start=warm_start,
            ipopt_max_iter=int(args.ipopt_max_iter),
            ipopt_options=ipopt_opts,
            snapshot_write_nl=rerun_nl if args.write_rerun_snapshot else False,
            allow_suboptimal_extract=False,
            solve_logfile_append=True,
        )

    save_opf_dict(data, out_dir)
    ax = data["SOCs"].plot(
        figsize=(15, 2), title=f"Offline SOC (IPOPT, resolved_by={resolved_by})"
    )
    ax.figure.savefig(out_dir / "offline_soc.pdf")
    plt.close(ax.figure)

    meta = {
        "resolved_by": resolved_by,
        "solver": "ipopt_pyomo",
        "run_utc": run_utc,
        "host": socket.gethostname(),
        "cwd": os.getcwd(),
        "argv": list(sys.argv),
        "cmdline": cmdline,
        "snapshot_dir": str(snapshot_dir),
        "manifest_file": str(snapshot_dir / "offline_snapshot_manifest.json"),
        "pv_horizon_file": str(snapshot_dir / PV_HORIZON_NAME),
        "traction_df_source": str(par.address_DF),
        "out_dir": str(out_dir),
        "schedule_start": st,
        "schedule_horizon": h,
        "time_limit_hours": args.time_limit_hours,
        "time_limit_sec": time_limit_sec,
        "ipopt_max_iter": int(args.ipopt_max_iter),
        "ipopt_tol": float(args.ipopt_tol),
        "ipopt_acceptable_tol": float(args.ipopt_acceptable_tol),
        "ipopt_constr_viol_tol": float(args.ipopt_constr_viol_tol),
        "ipopt_dual_inf_tol": float(args.ipopt_dual_inf_tol),
        "snapshot_had_nl": nl_path.is_file(),
        "compute_Ys_called": True,
        "offline_realtime_warm_start_enabled": not bool(args.no_offline_realtime_warm_start),
        "offline_realtime_warm_start_dir": warm_rt_dir_str,
        "offline_realtime_warm_start_built": warm_built,
        "ys_cache_enabled": not bool(args.no_ys_cache),
        "ys_cache_file": str(ys_cache),
        "ys_cache_loaded": bool(ys_loaded),
        "write_rerun_snapshot": bool(args.write_rerun_snapshot),
        "rerun_snapshot_nl": bool(args.write_rerun_snapshot) and rerun_nl,
        "checkpoint_iter_chunk": int(args.checkpoint_iter_chunk),
        "allow_suboptimal_checkpoint": bool(args.allow_suboptimal_checkpoint),
        "checkpoint_save_format": str(args.checkpoint_save_format),
        "objective_weights": objective_weights,
        "solver_options_ipopt": {
            "max_cpu_time": float(time_limit_sec),
            "max_iter": int(args.ipopt_max_iter),
            **ipopt_opts,
        },
    }
    (out_dir / "offline_resolve_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("完成。结果 CSV 在 %s，元数据 offline_resolve_meta.json", out_dir)


if __name__ == "__main__":
    main()
