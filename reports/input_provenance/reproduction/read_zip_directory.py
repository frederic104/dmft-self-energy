"""Inspect the remote ZIP directory only; abort if the server ignores Range."""
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

url = "https://zenodo.org/api/records/17215589/files/Data%20Files.zip/content"

def read_range(value):
    req = urllib.request.Request(url, headers={"Range": value})
    with urllib.request.urlopen(req, timeout=25) as response:
        if response.status != 206:
            raise RuntimeError(f"Range ignored ({response.status}); body not read")
        content_range = response.headers["Content-Range"]
        length = int(response.headers.get("Content-Length", "0"))
        if length > 1048576:
            raise RuntimeError("Directory range exceeds 1 MiB")
        data = response.read(1048577)
        if len(data) > 1048576:
            raise RuntimeError("Directory response exceeds 1 MiB")
        return data, content_range

tail, content_range = read_range("bytes=-65557")
eocd = tail.rfind(b"PK\x05\x06")
if eocd < 0:
    raise ValueError("No ZIP end record in bounded response")
_, disk, cd_disk, disk_count, count, size, offset, comment_len = struct.unpack_from("<4s4H2IH", tail, eocd)
if disk or cd_disk or disk_count != count or size > 1048576:
    raise ValueError("Unsupported multipart, ZIP64 or large directory")
total = int(content_range.split("/")[1])
start = total - len(tail)
if offset >= start and offset + size <= total:
    directory = tail[offset-start:offset-start+size]
else:
    directory, _ = read_range(f"bytes={offset}-{offset+size-1}")
entries = []
position = 0
while position < len(directory):
    fields = struct.unpack_from("<4s6H3I5H2I", directory, position)
    if fields[0] != b"PK\x01\x02":
        raise ValueError("Invalid central directory signature")
    n, e, c = fields[10:13]
    name = directory[position+46:position+46+n].decode("utf-8" if fields[3] & 2048 else "cp437")
    entries.append({"name": name, "uncompressed_size": fields[9]})
    position += 46+n+e+c
if len(entries) != count:
    raise ValueError("Directory entry count mismatch")
result = {"record": 17215589, "file": "Data Files.zip", "archive_size": total,
          "scope": "HTTP byte ranges for ZIP directory; no file payload extracted or saved",
          "central_directory_sha256": hashlib.sha256(directory).hexdigest(), "entries": entries}
Path(__file__).with_name("zenodo_directory.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({"count": count, "archive_size": total,
                  "non_hdf5_entries": [e for e in entries if not e["name"].endswith((".h5", "/"))]}, indent=2))
