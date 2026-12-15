"""Typed configuration loader for DataSyncOp."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class StorageConfig:
    data_root: Path
    staging_root: Path


@dataclass(frozen=True)
class HistoryRangeConfig:
    warmup_start_date: str = "2015-07-01"
    official_start_date: str = "2016-01-01"
    financial_start_year: int = 2015
    financial_start_quarter: int = 1
    calendar_start_date: str = "2015-01-01"
    calendar_end_date: str = "2027-12-31"


@dataclass(frozen=True)
class BaostockConfig:
    daily_k_workers: int = 1
    rpc_workers: int = 2
    request_interval_sec: float = 0.20
    max_retries: int = 3
    retry_backoff_sec: float = 2.0
    sync_all_indices: bool = True
    sync_etf_daily: bool = False
    pit_snapshot_freq: str = "quarterly"


@dataclass(frozen=True)
class QualityGateConfig:
    min_daily_stocks_2015: int = 1100
    min_daily_stocks_2016_2018: int = 2100
    min_daily_stocks_2019_2021: int = 3100
    min_daily_stocks_2022_plus: int = 4300
    # Legacy alias kept optional for backwards compatibility with existing tests
    min_daily_stocks_2015_2018: int | None = None
    min_market_turnover_rmb: float = 50_000_000_000.0

    def min_stocks_for_year(self, year: int) -> int:
        if self.min_daily_stocks_2015_2018 is not None and year <= 2018:
            return self.min_daily_stocks_2015_2018
        if year <= 2015:
            return self.min_daily_stocks_2015
        if year <= 2018:
            return self.min_daily_stocks_2016_2018
        if year <= 2021:
            return self.min_daily_stocks_2019_2021
        return self.min_daily_stocks_2022_plus


@dataclass(frozen=True)
class DataConfig:
    project_root: Path
    storage: StorageConfig
    history_range: HistoryRangeConfig = field(default_factory=HistoryRangeConfig)
    baostock: BaostockConfig = field(default_factory=BaostockConfig)
    core_indices: tuple[str, ...] = (
        "sh.000001",
        "sz.399001",
        "sh.000300",
        "sh.000016",
        "sh.000905",
        "sh.000852",
        "sz.399006",
        "sz.399102",
        "sh.000688",
    )
    min_ipo_days_for_trading: int = 60
    quality_gate: QualityGateConfig = field(default_factory=QualityGateConfig)

    @classmethod
    def from_yaml(cls, config_path: str | Path | None = None) -> DataConfig:
        project_root = Path(__file__).resolve().parents[2]
        cfg_file = Path(config_path) if config_path else project_root / "config" / "data_config.yaml"
        raw: dict[str, Any] = {}
        if cfg_file.exists():
            with open(cfg_file, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        st_raw = raw.get("storage", {})
        data_root = Path(st_raw.get("data_root", "data_store"))
        if not data_root.is_absolute():
            data_root = project_root / data_root
        staging_root = Path(st_raw.get("staging_root", "/tmp/stock_sd_baostock_staging"))

        hr = HistoryRangeConfig(**raw.get("history_range", {}))
        bs_cfg = BaostockConfig(**raw.get("baostock", {}))
        qg = QualityGateConfig(**raw.get("quality_gate", {}))
        core_idx = tuple(raw.get("core_indices", cls.core_indices))
        min_ipo = int(raw.get("universe_rules", {}).get("min_ipo_days_for_trading", 60))

        return cls(
            project_root=project_root,
            storage=StorageConfig(data_root=data_root, staging_root=staging_root),
            history_range=hr,
            baostock=bs_cfg,
            core_indices=core_idx,
            min_ipo_days_for_trading=min_ipo,
            quality_gate=qg,
        )
