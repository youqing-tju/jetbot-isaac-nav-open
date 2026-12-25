#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract individual GRScenes files from remote zip archives (HTTP Range, without full download).

GRScenes on ModelScope consists of two large zip archives:
  commercial_scenes.zip  23.8 GB
  home_scenes.zip        50.9 GB
Read the central directory at the end of a zip and download only selected entries to retrieve one office scene.

Usage::

    python3 tools/grscenes_fetch.py info
    python3 tools/grscenes_fetch.py list --grep MWF4WLIKTIFZIAABAAAAAEA8
    python3 tools/grscenes_fetch.py get "scenes/MWF4WLIKTIFZIAABAAAAAEA8_usd/" -o /opt/jetbot/assets/GRScenes
    python3 tools/grscenes_fetch.py get "Materials/" -o /opt/jetbot/assets/GRScenes

Dependencies: standard library only (urllib).
"""
from __future__ import annotations

import argparse
import io
import os
import re
import struct
import sys
import urllib.error
import urllib.request
import zipfile

DEFAULT_ZIP = ('https://www.modelscope.cn/api/v1/datasets/Shanghai_AI_Laboratory/'
               'GRScenes/repo?Revision=master&FilePath=scenes/GRScenes-100/commercial_scenes.zip')
BLOCK = 16 << 20


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable remote file usable by zipfile."""

    def __init__(self, url: str, block: int = BLOCK):
        super().__init__()
        self.url = url
        self.block = block
        self.pos = 0
        self._buf = b''
        self._buf_start = 0
        self.size = self._probe_size()

    def _request(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}'})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
            if r.status != 206:
                raise RuntimeError(f'range not supported (status {r.status})')
            return data

    def _probe_size(self) -> int:
        req = urllib.request.Request(self.url, headers={'Range': 'bytes=0-0'})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get('Content-Range', '')
            m = re.search(r'/(\d+)$', cr)
            if not m:
                raise RuntimeError(f'cannot parse size from {cr!r}')
            return int(m.group(1))

    # --- io.RawIOBase ---
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        start, end = self.pos, self.pos + n - 1
        # Use block cache for reads smaller than a block to avoid many small requests.
        if n <= self.block:
            if not (self._buf_start <= start and end < self._buf_start + len(self._buf)):
                bstart = (start // self.block) * self.block
                bend = min(bstart + self.block, self.size) - 1
                self._buf = self._request(bstart, bend)
                self._buf_start = bstart
            off = start - self._buf_start
            data = self._buf[off:off + n]
        else:
            data = self._request(start, end)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_zip(url: str) -> zipfile.ZipFile:
    f = HttpRangeFile(url)
    print(f'# remote zip {f.size / 1e9:.2f} GB', file=sys.stderr)
    return zipfile.ZipFile(f)


def human(n: int) -> str:
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024:
            return f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} TB'


def cmd_info(args):
    zf = open_zip(args.zip)
    infos = zf.infolist()
    total = sum(i.file_size for i in infos)
    print(f'entries={len(infos)} uncompressed={human(total)}')
    # Scene/model directory statistics
    scenes = sorted({i.filename.split("/")[1] for i in infos
                     if i.filename.startswith('scenes/') and '/' in i.filename[7:]})
    print(f'scene dirs={len(scenes)}')
    print('Example:', ', '.join(scenes[:5]))


def _match(name: str, pattern: str) -> bool:
    if pattern.endswith('/'):
        return name.startswith(pattern)
    return name == pattern


def cmd_list(args):
    zf = open_zip(args.zip)
    hits = [i for i in zf.infolist() if _match(i.filename, args.pattern)]
    if args.grep:
        hits = [i for i in hits if args.grep.lower() in i.filename.lower()]
    total = sum(i.file_size for i in hits)
    print(f'matched={len(hits)} uncompressed={human(total)}')
    for i in hits[:args.limit]:
        print(f'{human(i.file_size):>10s}  {i.filename}')
    if len(hits) > args.limit:
        print(f'... {len(hits) - args.limit} more')


def _safe_join(root: str, name: str) -> str:
    path = os.path.normpath(os.path.join(root, name))
    if not path.startswith(os.path.abspath(root) + os.sep):
        raise RuntimeError(f'unsafe path: {name}')
    return path


def cmd_get(args):
    zf = open_zip(args.zip)
    hits = [i for i in zf.infolist() if _match(i.filename, args.pattern)]
    if args.grep:
        hits = [i for i in hits if args.grep.lower() in i.filename.lower()]
    if not hits:
        raise SystemExit(f'no entry matches {args.pattern!r}')
    total = sum(i.file_size for i in hits)
    print(f'extracting {len(hits)} entries, {human(total)} -> {args.out}', flush=True)
    done = 0
    for idx, info in enumerate(hits, 1):
        if info.is_dir():
            continue
        dest = _safe_join(args.out, info.filename)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.islink(dest):
            done += info.file_size
            continue
        if os.path.isfile(dest) and os.path.getsize(dest) == info.file_size:
            done += info.file_size
            continue
        with zf.open(info) as src, open(dest, 'wb') as fh:
            while True:
                chunk = src.read(8 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        done += info.file_size
        if idx % 50 == 0 or idx == len(hits):
            print(f'  [{idx}/{len(hits)}] {done / 1e9:.2f}/{total / 1e9:.2f} GB  {info.filename}',
                  flush=True)
    print('DONE', flush=True)


def resolve_direct(url: str, timeout: int = 30) -> str:
    """Resolve redirecting API download URL to direct CDN URL to avoid a redirect per entry."""
    req = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        r.read()
        return r.geturl()


def fetch_range(url: str, start: int, end: int) -> bytes:
    """Stateless Range read, thread safe."""
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(req, timeout=180) as r:
        if r.status != 206:
            raise RuntimeError(f'range not supported (status {r.status})')
        return r.read()


def _read_entry(info: zipfile.ZipInfo, url: str) -> bytes:
    """Read compressed data directly from central directory metadata and decompress, avoiding shared zipfile lock."""
    import binascii
    import zlib
    hdr = fetch_range(url, info.header_offset, info.header_offset + 29)
    (sig, ver, flags, method, mtime, mdate, crc, csize, usize, nlen, elen) = \
        struct.unpack('<IHHHHHIIIHH', hdr)
    if sig != 0x04034b50:
        raise RuntimeError(f'bad local header for {info.filename}')
    data_start = info.header_offset + 30 + nlen + elen
    raw = fetch_range(url, data_start, data_start + info.compress_size - 1) \
        if info.compress_size else b''
    if method == 0:
        data = raw
    elif method == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise RuntimeError(f'unsupported compression method {method} for {info.filename}')
    if len(data) != info.file_size:
        raise RuntimeError(f'size mismatch for {info.filename}: {len(data)} != {info.file_size}')
    if info.CRC and (binascii.crc32(data) & 0xffffffff) != info.CRC:
        raise RuntimeError(f'crc mismatch for {info.filename}')
    return data


def cmd_get_many(args):
    """Batch extract from prefix list; independent Range requests per entry, parallel threads."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    prefixes = []
    with open(args.from_file) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith('#'):
                prefixes.append(line)
    direct = resolve_direct(args.zip)
    print(f'# direct CDN: {direct.split("?")[0]}', flush=True)
    zf = open_zip(direct)
    hits = [i for i in zf.infolist()
            if any(i.filename.startswith(p) for p in prefixes) and not i.is_dir()]
    total = sum(i.file_size for i in hits)
    print(f'prefixes={len(prefixes)} entries={len(hits)} total={human(total)} '
          f'jobs={args.jobs}', flush=True)

    lock = threading.Lock()
    done = {'n': 0, 'bytes': 0, 'fail': 0}
    t0 = time.time()
    state = {'direct': direct}

    def _fetch(info):
        last = None
        for attempt in range(3):
            try:
                return _read_entry(info, state['direct'])
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code not in (401, 403, 400):
                    raise
                with lock:  # Signed link expired; resolve it again
                    state['direct'] = resolve_direct(args.zip)
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
                last = exc
                if attempt < 2:
                    time.sleep(1.0+attempt)
        raise last

    def work(info):
        dest = _safe_join(args.out, info.filename)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest) and os.path.getsize(dest) == info.file_size:
            with lock:
                done['n'] += 1
                done['bytes'] += info.file_size
            return
        data = _fetch(info)
        tmp = dest + '.part'
        with open(tmp, 'wb') as fh:
            fh.write(data)
        os.replace(tmp, dest)
        with lock:
            done['n'] += 1
            done['bytes'] += info.file_size
            if done['n'] % 200 == 0:
                el = time.time() - t0
                print(f"  [{done['n']}/{len(hits)}] {done['bytes']/1e9:.2f}/{total/1e9:.2f} GB "
                      f"{done['bytes']/max(el,1e-6)/1e6:.1f} MB/s", flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(work, i): i for i in hits}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as exc:
                done['fail'] += 1
                print(f"FAIL {futs[f].filename}: {exc}", flush=True)
    el = time.time() - t0
    print(f"DONE {done['n']} files {done['bytes']/1e9:.2f} GB in {el/60:.1f} min "
          f"({done['bytes']/max(el,1e-6)/1e6:.1f} MB/s), failures={done['fail']}", flush=True)
    if done['fail']:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default=DEFAULT_ZIP)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('info')
    p.set_defaults(func=cmd_info)

    p = sub.add_parser('list')
    p.add_argument('pattern', nargs='?', default='')
    p.add_argument('--grep')
    p.add_argument('--limit', type=int, default=40)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser('get')
    p.add_argument('pattern')
    p.add_argument('-o', '--out', required=True)
    p.add_argument('--grep')
    p.set_defaults(func=cmd_get)

    p = sub.add_parser('get-many')
    p.add_argument('--from-file', required=True, help='One ZIP prefix per line')
    p.add_argument('-o', '--out', required=True)
    p.add_argument('--jobs', type=int, default=12)
    p.set_defaults(func=cmd_get_many)

    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
