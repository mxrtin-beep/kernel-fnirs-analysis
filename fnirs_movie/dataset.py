"""Listing and downloading ds009191 (OpenNeuro's public S3 bucket) and the Inscapes film."""
import html
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path("data")
RAW = DATA / "raw"
BUCKET = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds009191"
FILM_URL = "https://headspacestudios.s3.amazonaws.com/01_Inscapes_NoScannerSound_h264.mov"
FILM = DATA / "inscapes.mov"


def list_keys():
    """All (key, size) pairs in the dataset, cached on disk."""
    cache = DATA / "keys.json"
    if cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text())]
    keys, token = [], None
    while True:
        url = f"{BUCKET}?list-type=2&prefix={DATASET}/&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        xml = urllib.request.urlopen(url).read().decode()
        keys += [(html.unescape(k), int(s)) for k, s in
                 re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", xml)]
        more = re.search(r"<NextContinuationToken>(.*?)<", xml)
        if not more:
            break
        token = html.unescape(more[1])
    DATA.mkdir(exist_ok=True)
    cache.write_text(json.dumps(keys))
    return keys


def fetch(key, size, tries=4):
    """Download one object unless a complete copy is already there."""
    path = RAW / key
    if path.exists() and path.stat().st_size == size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    error = None
    for _ in range(tries):
        try:
            urllib.request.urlretrieve(f"{BUCKET}/{key}", path)
            if path.stat().st_size == size:
                return path
        except OSError as exc:
            error = exc
    raise RuntimeError(f"could not download {key}: {error}")


def fetch_metadata():
    """Events, optodes and scans tables for the movie task (small files)."""
    wanted = ("restinscape_events.tsv", "restinscape_channels.tsv", "_optodes.tsv", "_scans.tsv", "participants.tsv")
    small = [k for k in list_keys() if k[0].endswith(wanted)]
    with ThreadPoolExecutor(24) as pool:
        list(pool.map(lambda k: fetch(*k), small))


def fetch_film():
    if not FILM.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(FILM_URL, FILM)
    return FILM


def recordings():
    """(key, size) of every restinscape SNIRF file."""
    return sorted(k for k in list_keys() if k[0].endswith("task-restinscape_nirs.snirf"))


def battery_recordings(visit="ses-5"):
    """(key, size) of the no-film cognitive battery recordings of one visit."""
    return sorted(k for k in list_keys()
                  if k[0].endswith(f"{visit}_task-cognitivebattery_nirs.snirf"))


def channels_table(key):
    want = key.replace("_nirs.snirf", "_channels.tsv")
    return next(k for k in list_keys() if k[0] == want)
