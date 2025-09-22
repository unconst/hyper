import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import lz4.frame
import orjson
import polars as pl
from multiprocessing import Pool, cpu_count
from rich.console import Console
from rich.progress import Progress, BarColumn, TaskProgressColumn, TimeRemainingColumn

console = Console()
logger = logging.getLogger(__name__)


def daterange(start: datetime, end: datetime):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def collect_raw_files_for_date(raw_root: Path, date_str: str) -> List[Path]:
    day_dir = raw_root / date_str
    if not day_dir.exists():
        return []
    return sorted([p for p in day_dir.glob("*.lz4") if p.is_file()])


def parse_lz4_events_file(file_path: Path) -> Optional[pl.DataFrame]:
    recs = []
    try:
        with lz4.frame.open(file_path, "rb") as f:
            for line in f:
                try:
                    block = orjson.loads(line)
                except Exception:
                    continue

                for ev in block.get("events", []):
                    try:
                        if isinstance(ev, (list, tuple)) and len(ev) == 2:
                            _, fill = ev
                        else:
                            fill = ev
                        recs.append((
                            fill.get("time"),
                            fill.get("coin"),
                            float(fill.get("px")),
                            float(fill.get("sz")),
                            fill.get("side"),
                        ))
                    except Exception:
                        continue
    except Exception as e:
        logger.warning(f"Failed reading {file_path}: {e}")
        return None

    if not recs:
        return None

    return pl.DataFrame(recs, schema=["time", "coin", "px", "sz", "side"], orient="row")


def process_day(args: Tuple[str, str, Path, Path]) -> str:
    """Worker: process all raw files for a single date into one parquet file."""
    date_str, raw_root, processed_root = args
    files = collect_raw_files_for_date(raw_root, date_str)
    if not files:
        return f"⚠️ No raw files for {date_str}"

    dfs = []
    for fp in files:
        df = parse_lz4_events_file(fp)
        if df is not None and df.height > 0:
            dfs.append(df)

    if not dfs:
        return f"⚠️ No events parsed for {date_str}"

    df_all = pl.concat(dfs)
    df_all = df_all.with_columns([
        (pl.col("time") * 1_000_000).cast(pl.Datetime(time_unit="us")).alias("time")
    ])

    # Sort by time before grouping
    df_all = df_all.sort("time")

    # Aggregate into 1-minute buckets
    minute_df = df_all.group_by_dynamic("time", every="1m").agg([
        pl.mean("px").alias("px"),
        pl.sum("sz").alias("sz"),
        ((pl.col("side") == "B").mean() - (pl.col("side") == "A").mean()).alias("imbalance"),
        pl.n_unique("coin").alias("n_coins"),
    ])
    # Write out one Parquet per day
    out_dir = processed_root
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{date_str}.parquet"
    minute_df.write_parquet(out_file)

    return f"💾 {date_str}: wrote {out_file}"


def preprocess_range(start_str: str, end_str: str,raw_root: Path, processed_root: Path, workers: Optional[int] = None):
    start_dt = datetime.strptime(start_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    dates = [d.strftime("%Y%m%d") for d in daterange(start_dt, end_dt)]

    n_workers = workers or cpu_count()
    console.print(f"[bold cyan]Processing {len(dates)} day(s) using {n_workers} workers[/bold cyan]")

    tasks = [(ds, raw_root, processed_root) for ds in dates]

    with Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
    ) as progress:
        task_id = progress.add_task("Days", total=len(dates))

        with Pool(processes=n_workers) as pool:
            for msg in pool.imap_unordered(process_day, tasks, chunksize=1):
                progress.console.log(msg)
                progress.update(task_id, advance=1)


if __name__ == "__main__":
    import click

    @click.command()
    @click.option("--start", required=True, help="Start date (YYYYMMDD).")
    @click.option("--end", required=True, help="End date (YYYYMMDD).")
    @click.option("--raw-dir", default="./raw", show_default=True, help="Root directory for raw .lz4 files")
    @click.option("--out-dir", default="./processed", show_default=True, help="Output root directory for processed parquet files")
    @click.option("--workers", default=None, type=int, help="Number of worker processes (defaults to CPU cores)")
    @click.option("--debug", is_flag=True, help="Enable debug logging.")
    def cli(start, end, raw_dir, out_dir, workers, debug):
        logging.basicConfig(
            level=logging.DEBUG if debug else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        preprocess_range(start, end, Path(raw_dir), Path(out_dir), workers)

    cli()
