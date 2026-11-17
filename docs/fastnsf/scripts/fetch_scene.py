"""Read only the ZIP members needed for the single AV2 val scene."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import zipfile
import requests

root = Path(sys.argv[1])
scene = "25e5c600-36fe-3245-9cc0-40ef91620c22"
revision = "e16957f1b6093c912c7f90844b8a023e419145ff"
target = root / "data" / "source"
target.mkdir(exist_ok=True)
urls = [f"https://{host}/kin-zhang/OpenSceneFlow/resolve/{revision}/demo-data-v2.zip"
        for host in ("huggingface.co", "hf-mirror.com")]
tail_size = 65536 + 4096
range_pattern = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def fetch(url, first, last=None):
    interval = f"-{first}" if last is None else f"{first}-{last}"
    with requests.get(url, headers={"Range": "bytes=" + interval}, timeout=(6, 25),
                      stream=True) as response:
        match = range_pattern.fullmatch(response.headers.get("Content-Range", ""))
        if response.status_code != 206 or not match:
            raise ValueError(f"range {interval}: HTTP {response.status_code}")
        a, b, length = map(int, match.groups())
        expected = (length - first, length - 1) if last is None else (first, last)
        if (a, b) != expected:
            raise ValueError(f"range {interval}: received {a}-{b}")
        return a, length, response.content


for url in urls:
    try:
        offset, length, tail = fetch(url, tail_size)
        print(f"Archive host={url.split('/')[2]}, length={length}", flush=True)
        break
    except (requests.RequestException, ValueError) as error:
        print(f"Archive host={url.split('/')[2]} probe failed: {type(error).__name__}", flush=True)
else:
    raise SystemExit("No archive range endpoint available")
sparse = root / "data" / ".ranges.zip"
with sparse.open("wb") as handle:
    handle.truncate(length)
    handle.seek(offset)
    handle.write(tail)

with zipfile.ZipFile(sparse) as archive:
    files = sorted(archive.infolist(), key=lambda info: info.header_offset)
    selected = [info for info in files if "/val/" in "/" + info.filename
                and Path(info.filename).name in {scene + ".h5", "index_total.pkl", "index_eval.pkl"}]
    print([(info.filename, info.file_size, info.compress_size) for info in selected], flush=True)
    if len(selected) != 3 or len({Path(info.filename).name for info in selected}) != 3:
        raise ValueError("Unexpected val member layout")
    ranges = []
    for info in selected:
        i = files.index(info)
        start = info.header_offset
        end = min(files[i + 1].header_offset if i + 1 < len(files) else offset, offset)
        chunk = 4 * 1024 * 1024
        ranges.extend((pos, min(pos + chunk, end) - 1) for pos in range(start, end, chunk))

fd = os.open(sparse, os.O_WRONLY)
def save_range(bounds):
    first, last = bounds
    for attempt in range(5):
        try:
            a, full, data = fetch(url, first, last)
            if full != length or len(data) != last - first + 1:
                raise ValueError(f"truncated range {first}-{last}")
            if os.pwrite(fd, data, a) != len(data):
                raise OSError("short disk write")
            return len(data)
        except (requests.RequestException, OSError, ValueError) as error:
            if attempt == 4:
                raise RuntimeError(f"failed byte range {first}-{last}: {type(error).__name__}")
            time.sleep(1 + attempt)

try:
    with ThreadPoolExecutor(max_workers=20) as pool:
        pending = [pool.submit(save_range, bounds) for bounds in ranges]
        downloaded = 0
        for count, future in enumerate(as_completed(pending), start=1):
            downloaded += future.result()
            if count == 1 or count % 10 == 0 or count == len(ranges):
                print(f"Ranges {count}/{len(ranges)}; bytes {downloaded}", flush=True)
finally:
    os.close(fd)

with zipfile.ZipFile(sparse) as archive:
    for info in selected:
        path = target / Path(info.filename).name
        with archive.open(info) as source, path.with_suffix(path.suffix + ".part").open("wb") as out:
            shutil.copyfileobj(source, out, 1024 * 1024)
        path.with_suffix(path.suffix + ".part").replace(path)
        print(f"CRC verified {info.filename}", flush=True)
sparse.unlink()
(root / "data" / "archive-source.json").write_text(json.dumps({
    "url": url, "revision": revision, "archive_bytes": length,
    "members": [{"name": info.filename, "crc32": f"{info.CRC:08x}", "bytes": info.file_size}
                for info in selected],
}, indent=2) + "\n")
