#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
final_mixed：读取 log_mixed（或同目录结构）跑完后的结果，一条龙做
  - 潮流/OPF 购电成本、相对离线基准倍数
  - 记录 CSV（recordDF）约束可行性统计
  - 若干对比图（总成本柱状、分步/累计成本、平均 SOC），每种图同时输出 PDF 与 PNG（便于在 VS Code/Cursor 中预览）

用法::

    python final_mixed.py --result-dir ./experiments/mixed_ipopt/log_mixed_ipopt_2h
    python final_mixed.py --result-dir ./experiments/mixed_ipopt/log_mixed_ipopt_2h --pv-csv ./custom/PV.csv

默认电价序列用结果目录下的 PV_Price_Noised.csv（与 log_mixed 一致）。
离线购电成本默认与 log_mixed 一致：潮流 p_ins 取前 (offline_horizon - online_horizon) 步，
实时两条用全长；可用 --no-trim-offline 改为全长对比。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Funcs.utils.repo_paths import REPO_ROOT


def cost_compute(
    p_ins: pd.DataFrame,
    pv_price: pd.DataFrame,
    delta_t: float,
) -> tuple[float, pd.Series]:
    """与 log_mixed 一致：仅计购电 max(p_in,0)，按 PRICE 加权；自动截断到 p_ins 与电价较短长度。"""
    p_nonneg = p_ins.astype("float").reset_index(drop=True).clip(lower=0)
    price_s = pv_price["PRICE"].reset_index(drop=True)
    n = min(len(p_nonneg), len(price_s))
    p_nonneg = p_nonneg.iloc[:n]
    price_s = price_s.iloc[:n]
    df_cost = delta_t * price_s * p_nonneg.sum(axis=1)
    return float(df_cost.sum()), df_cost


def load_pv_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if "time" in df.columns:
        df = df.drop(columns=["time"])
    if "PRICE" not in df.columns:
        raise ValueError(f"{path} 缺少 PRICE 列")
    return df


def load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    df = pd.read_csv(path, index_col=0)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df


def read_horizons(result_root: Path) -> tuple[int | None, int | None]:
    summary_p = result_root / "summary.json"
    if not summary_p.is_file():
        return None, None
    with open(summary_p, encoding="utf-8") as f:
        s = json.load(f)
    return s.get("offline_horizon"), s.get("online_horizon")


def summarize_record_df(path: Path) -> dict | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    row_ok = df.all(axis=1)
    viol_by = {col: int((~df[col]).sum()) for col in df.columns}
    return {
        "n_steps": int(len(df)),
        "n_all_ok": int(row_ok.sum()),
        "n_any_violation": int((~row_ok).sum()),
        "violations_by_constraint": viol_by,
    }


def reverse_grid_stats(p_ins: pd.DataFrame, tol: float = 1e-6) -> dict:
    x = p_ins.astype(float)
    neg = x < -tol
    return {
        "n_cells_negative": int(neg.sum().sum()),
        "min_p_in": float(x.min().min()),
    }


def _save_fig_both(fig, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=140, bbox_inches="tight")


def plot_bar_totals(out_dir: Path, labels: list[str], costs: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, costs, color=["#4c72b0", "#55a868", "#c44e52"])
    ax.set_ylabel("Total cost")
    ax.set_title("Grid purchase cost")
    fig.tight_layout()
    _save_fig_both(fig, out_dir, "cost_total_bar_pf")
    plt.close(fig)


def plot_cost_lines(out_dir: Path, series: dict[str, pd.Series], title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 4))
    for name, s in series.items():
        ax.plot(np.arange(len(s)), s.values, label=name, linewidth=0.8, alpha=0.9)
    ax.set_xlabel("time step")
    ax.set_ylabel("cost")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    stem = Path(fname).stem
    _save_fig_both(fig, out_dir, stem)
    plt.close(fig)


def plot_cum_cost(out_dir: Path, series: dict[str, pd.Series]) -> None:
    fig, ax = plt.subplots(figsize=(14, 4))
    for name, s in series.items():
        ax.plot(np.arange(len(s)), np.cumsum(s.values), label=name, linewidth=1.0)
    ax.set_xlabel("time step")
    ax.set_ylabel("cumulative cost")
    ax.set_title("Cumulative purchase cost (PF)")
    ax.legend()
    fig.tight_layout()
    _save_fig_both(fig, out_dir, "cost_cumulative_pf")
    plt.close(fig)


def mean_soc_series(soc_csv: Path) -> pd.Series:
    df = load_csv(soc_csv)
    return df.mean(axis=1)


def plot_mean_soc(out_dir: Path, curves: dict[str, pd.Series], title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 4))
    for name, s in curves.items():
        ax.plot(np.arange(len(s)), s.values, label=name, linewidth=1.0)
    ax.set_xlabel("time step")
    ax.set_ylabel("Mean SOC (avg. over stations)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    stem = Path(fname).stem
    _save_fig_both(fig, out_dir, stem)
    plt.close(fig)


def run_analysis(
    result_root: str | Path,
    pv_csv: str | Path | None = None,
    *,
    delta_t: float = 1.0,
    no_trim_offline: bool = False,
    verbose: bool = True,
) -> dict:
    """
    执行与 main() 相同的分析，返回 metrics 字典（并写入 analysis/metrics.json 与同 stem 的 PDF+PNG）。
    Notebook 与 CLI 共用此入口。
    """
    root = Path(result_root).expanduser().resolve()
    pv_path = (
        Path(pv_csv).expanduser().resolve()
        if pv_csv
        else root / "PV_Price_Noised.csv"
    )
    out_dir = root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    pv = load_pv_csv(pv_path)
    offline_h, online_h = read_horizons(root)

    offline_pf = root / "offline" / "powerflow" / "p_ins.csv"
    cplx_pf = root / "realtime_cplx" / "powerflow" / "p_ins.csv"
    dec_pf = root / "realtime_decoupled" / "powerflow" / "p_ins.csv"

    offline_opf_p = root / "offline" / "p_ins.csv"
    cplx_opf_p = root / "realtime_cplx" / "p_ins.csv"
    dec_opf_p = root / "realtime_decoupled" / "p_ins.csv"

    metrics: dict = {
        "result_dir": str(root),
        "pv_csv": str(pv_path),
        "horizons_from_summary": {"offline_horizon": offline_h, "online_horizon": online_h},
    }

    # ----- PF 成本 -----
    if offline_pf.is_file() and cplx_pf.is_file() and dec_pf.is_file():
        p_off = load_csv(offline_pf)
        p_c = load_csv(cplx_pf)
        p_d = load_csv(dec_pf)

        if (
            not no_trim_offline
            and offline_h is not None
            and online_h is not None
            and offline_h > online_h
        ):
            h_off = offline_h - online_h
            p_off_cost = p_off.iloc[:h_off]
            metrics["cost_window"] = "offline_first_(T-T_online)_vs_realtime_full"
            metrics["offline_pf_cost_steps"] = h_off
        else:
            p_off_cost = p_off
            metrics["cost_window"] = "full_length_all"

        c_off, s_off = cost_compute(p_off_cost, pv, delta_t)
        c_c, s_c = cost_compute(p_c, pv, delta_t)
        c_d, s_d = cost_compute(p_d, pv, delta_t)

        metrics["cost_pf_p_ins"] = {
            "offline": c_off,
            "realtime_cplx": c_c,
            "realtime_decoupled": c_d,
        }
        metrics["ratio_to_offline_pf"] = {
            "realtime_cplx": float(c_c / c_off) if c_off > 0 else None,
            "realtime_decoupled": float(c_d / c_off) if c_off > 0 else None,
        }
        metrics["reverse_p_in_pf"] = {
            "offline": reverse_grid_stats(p_off),
            "realtime_cplx": reverse_grid_stats(p_c),
            "realtime_decoupled": reverse_grid_stats(p_d),
        }

        plot_bar_totals(
            out_dir,
            ["offline algorithm", "our algorithm", "decoupled algorithm"],
            [c_off, c_c, c_d],
        )
        plot_cost_lines(
            out_dir,
            {
                "offline PF": s_off,
                "cplx PF": s_c,
                "decoupled PF": s_d,
            },
            "Per-step purchase cost (PF p_ins)",
            "cost_per_step_pf.pdf",
        )
        # 累计长度不一也能画（各自横轴）
        plot_cum_cost(out_dir, {"offline": s_off, "cplx": s_c, "decoupled": s_d})
    else:
        metrics["cost_pf_p_ins"] = None
        metrics["note_pf"] = "缺少部分 powerflow/p_ins.csv，已跳过 PF 成本与相关图"

    # ----- OPF 层 p_ins 成本（可选对比） -----
    opf_block = {}
    if offline_opf_p.is_file():
        po = load_csv(offline_opf_p)
        if (
            not no_trim_offline
            and offline_h is not None
            and online_h is not None
            and offline_h > online_h
        ):
            po = po.iloc[: offline_h - online_h]
        co, _ = cost_compute(po, pv, delta_t)
        opf_block["offline"] = co
    if cplx_opf_p.is_file():
        cc, _ = cost_compute(load_csv(cplx_opf_p), pv, delta_t)
        opf_block["realtime_cplx"] = cc
    if dec_opf_p.is_file():
        # decoupled 的 OPF 可能叫 p_in_up 等，无 p_ins 则跳过
        cd, _ = cost_compute(load_csv(dec_opf_p), pv, delta_t)
        opf_block["realtime_decoupled"] = cd
    if opf_block:
        metrics["cost_opf_p_ins"] = opf_block
        if "offline" in opf_block and opf_block["offline"] and opf_block["offline"] > 0:
            ref = opf_block["offline"]
            metrics["ratio_to_offline_opf"] = {
                k: float(v / ref)
                for k, v in opf_block.items()
                if k != "offline" and v is not None
            }
        soc_opf = {
            "offline OPF": root / "offline" / "SOCs.csv",
            "cplx OPF": root / "realtime_cplx" / "SOCs.csv",
            "decoupled OPF": root / "realtime_decoupled" / "SOCs.csv",
        }
        if all(p.is_file() for p in soc_opf.values()):
            plot_mean_soc(
                out_dir,
                {k: mean_soc_series(v) for k, v in soc_opf.items()},
                "Mean SOC (OPF)",
                "mean_soc_opf.pdf",
            )

    # ----- log_mixed summary（含再生能量利用 regen） -----
    summary_path = root / "summary.json"
    if summary_path.is_file():
        with open(summary_path, encoding="utf-8") as f:
            summary_data = json.load(f)
        if isinstance(summary_data.get("regen"), dict):
            metrics["regen"] = summary_data["regen"]

    # ----- recordDF ----------
    metrics["feasibility_record_cplx"] = summarize_record_df(
        root / "realtime_cplx" / "recordDF.csv"
    )
    metrics["feasibility_record_decoupled"] = summarize_record_df(
        root / "realtime_decoupled" / "recordDF.csv"
    )

    out_json = out_dir / "metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    if verbose:
        print(json.dumps(metrics.get("cost_pf_p_ins") or {}, indent=2))
        print(
            "ratio_to_offline_pf:",
            json.dumps(metrics.get("ratio_to_offline_pf") or {}, indent=2),
        )
        if metrics.get("cost_opf_p_ins"):
            print("cost_opf_p_ins:", json.dumps(metrics["cost_opf_p_ins"], indent=2))
        if metrics.get("regen"):
            print("regen:", json.dumps(metrics["regen"], indent=2, ensure_ascii=False))
        print("已写入:", out_json)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="log_mixed 结果：指标 + 图 + 离线对比")
    parser.add_argument(
        "--result-dir",
        type=str,
        default=str(REPO_ROOT / "experiments" / "mixed_ipopt" / "log_mixed_ipopt"),
        help="log_mixed/log_mixed_ipopt 输出根目录",
    )
    parser.add_argument(
        "--pv-csv",
        type=str,
        default=None,
        help="电价/光伏 CSV，默认 <result-dir>/PV_Price_Noised.csv",
    )
    parser.add_argument(
        "--delta-t",
        type=float,
        default=1.0,
        help="成本时间步长系数，与 log_mixed 一致用 1",
    )
    parser.add_argument(
        "--no-trim-offline",
        action="store_true",
        help="离线成本不用截断，全长 p_ins 与实时对齐",
    )
    args = parser.parse_args()
    run_analysis(
        args.result_dir,
        args.pv_csv,
        delta_t=args.delta_t,
        no_trim_offline=args.no_trim_offline,
        verbose=True,
    )


if __name__ == "__main__":
    main()
