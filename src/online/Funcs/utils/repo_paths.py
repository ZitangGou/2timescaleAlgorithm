# -*- coding: utf-8 -*-
"""
本仓库根目录解析。请从项目根目录运行脚本（或保证 `Funcs` 在 PYTHONPATH 中）。

用法::

    from Funcs.utils.repo_paths import REPO_ROOT, repo_path
    csv_path = repo_path("Data", "load_avg", "PF_org_load_avg", "PF_18h.csv")
"""
from __future__ import annotations

from pathlib import Path

# 本文件位于 Funcs/utils/ → 向上两级为仓库根目录
_REPO_ROOT = Path(__file__).resolve().parents[2]

REPO_ROOT: Path = _REPO_ROOT


def repo_path(*parts: str) -> Path:
    """返回仓库根目录下的 ``Path``。"""
    return _REPO_ROOT.joinpath(*parts)


def ensure_log_final_dir(log: str) -> Path:
    """
    在相对路径 ``./{log}/final`` 下创建目录（当前工作目录应为仓库根）。
    用于 final / finalProcess 等按单次实验 log 出图时的输出位置。
    """
    d = Path(log) / "final"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_final_file(log: str, filename: str) -> str:
    """返回给 ``savefig`` 用的相对路径字符串：``./{log}/final/{filename}``。"""
    return f"./{log}/final/{filename}"
