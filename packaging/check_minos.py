"""Fail if any Mach-O file in the app needs a newer macOS than the limit (arm64 slice). Usage: check_minos.py APP 11.0"""
import os
import re
import subprocess
import sys

MAGIC = {b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\xca\xfe\xba\xbf"}


def version(v):
    return tuple(int(x) for x in (v + ".0").split(".")[:2])


def minos(path):
    """(version or None) from LC_BUILD_VERSION / LC_VERSION_MIN_MACOSX of the arm64 slice."""
    r = subprocess.run(["otool", "-arch", "arm64", "-l", path], capture_output=True, text=True)
    out = r.stdout
    m = re.search(r"cmd LC_BUILD_VERSION\s.*?\n\s*minos ([\d.]+)", out, re.S) or \
        re.search(r"cmd LC_VERSION_MIN_MACOSX\s.*?\n\s*version ([\d.]+)", out, re.S)
    return m.group(1) if m else None


def main(app, limit):
    checked, bad, unknown, highest = 0, [], [], (0, 0)
    for root, _dirs, files in os.walk(app):
        for name in files:
            p = os.path.join(root, name)
            if os.path.islink(p) or name.endswith(".class"):
                continue
            with open(p, "rb") as f:
                if f.read(4) not in MAGIC:
                    continue
            v = minos(p)
            checked += 1
            if v is None:
                unknown.append(os.path.relpath(p, app))
                continue
            highest = max(highest, version(v))
            if version(v) > version(limit):
                bad.append(f"{v}  {os.path.relpath(p, app)}")
    print(f"macOS check: {checked} Mach-O files, highest minimum system {highest[0]}.{highest[1]}, limit {limit}")
    for x in unknown:
        print("  no arm64 version record:", x)
    for x in bad:
        print("  TOO NEW:", x)
    return 1 if bad or unknown or not checked else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
