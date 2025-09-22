import os
import asyncio
import logging
import aioboto3
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from datetime import datetime, timedelta
from rich.progress import Progress, BarColumn, DownloadColumn, TransferSpeedColumn, TimeRemainingColumn

load_dotenv()

BUCKET = "hl-mainnet-node-data"
PREFIX_BASE = "node_fills_by_block/hourly"
LOCAL_DIR = "./raw"
CHUNK_SIZE = 1024 * 1024

os.makedirs(LOCAL_DIR, exist_ok=True)


def destination_for_key(key: str):
    """Map S3 key to local path and .part temp file."""
    parts = key.split("/")
    date_str, fname = parts[-2], parts[-1]
    local_dir = os.path.join(LOCAL_DIR, date_str)
    os.makedirs(local_dir, exist_ok=True)
    final = os.path.join(local_dir, fname)
    tmp = final + ".part"
    return final, tmp


def daterange(start: datetime, end: datetime):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


async def list_keys_for_date(s3_client, dt: datetime):
    """List all keys for a given date folder."""
    dd = dt.strftime("%Y%m%d")
    prefix = f"{PREFIX_BASE}/{dd}/"
    keys = []
    paginator = s3_client.get_paginator("list_objects_v2")
    async for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix, RequestPayer="requester"):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".lz4"):
                keys.append(obj["Key"])
    return sorted(keys)


async def download_key(s3_client, key: str, sem: asyncio.Semaphore, progress: Progress, task_id):
    async with sem:
        final, tmp = destination_for_key(key)
        if os.path.exists(final) and os.path.getsize(final) > 0:
            progress.remove_task(task_id)
            return

        try:
            resp = await s3_client.get_object(Bucket=BUCKET, Key=key, RequestPayer="requester")
            total_size = resp.get("ContentLength", 0)
            body = resp["Body"]
            progress.update(task_id, total=total_size)

            with open(tmp, "wb") as f:
                while True:
                    chunk = await body.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    f.write(chunk)
                    progress.update(task_id, advance=len(chunk))

            os.replace(tmp, final)
            logging.info(f"[DL DONE] {key}")
        except Exception as e:
            logging.error(f"[DL FAIL] {key}: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)
        finally:
            progress.remove_task(task_id)


async def run(start_date: str, end_date: str, max_concurrent: int = 8):
    session = aioboto3.Session()
    async with session.client(
        "s3",
        region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        config=Config(retries={"max_attempts": 10, "mode": "standard"})
    ) as s3_client:
        sem = asyncio.Semaphore(max_concurrent)
        with Progress(
            "[progress.description]{task.description}",
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
        ) as progress:
            tasks = []
            for dt in daterange(
                datetime.strptime(start_date, "%Y%m%d"),
                datetime.strptime(end_date, "%Y%m%d"),
            ):
                keys = await list_keys_for_date(s3_client, dt)
                if not keys:
                    logging.warning(f"No keys for {dt.strftime('%Y%m%d')}")
                    continue
                for key in keys:
                    final, _ = destination_for_key(key)
                    if os.path.exists(final) and os.path.getsize(final) > 0:
                        continue
                    task_id = progress.add_task(f"{os.path.basename(key)}", total=0)
                    tasks.append(download_key(s3_client, key, sem, progress, task_id))
            if tasks:
                await asyncio.gather(*tasks)


if __name__ == "__main__":
    import click

    @click.command()
    @click.option("--start", required=True, help="Start date (YYYYMMDD).")
    @click.option("--end", required=True, help="End date (YYYYMMDD).")
    @click.option("--max-concurrent", default=8, show_default=True, help="Concurrent downloads.")
    @click.option("--debug", is_flag=True, help="Enable debug logging.")
    def cli(start, end, max_concurrent, debug):
        logging.basicConfig(
            level=logging.DEBUG if debug else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        asyncio.run(run(start, end, max_concurrent))

    cli()
