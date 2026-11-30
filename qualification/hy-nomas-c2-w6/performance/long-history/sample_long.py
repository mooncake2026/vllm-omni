"""Sample device contention on the three designated pairs. Requires Linux and nvidia-smi."""
import json
from pathlib import Path
import subprocess
import sys
import time


root = Path(sys.argv[1]).resolve()
pairs = {"2": "pairA", "3": "pairA", "4": "pairB", "5": "pairB", "6": "pairC", "7": "pairC"}


def query(name, fields):
    output = subprocess.check_output(["nvidia-smi", "-i", "2,3,4,5,6,7", "--query-" + name + "=" + fields,
                                     "--format=csv,noheader,nounits"], timeout=8, universal_newlines=True)
    return [line.split(", ") for line in output.strip().splitlines() if line.strip()]


def process_role(pid):
    try:
        p = Path("/proc") / pid
        commands = (p / "cmdline").read_bytes().split(b"\0")
        if any(arg.endswith((root.name + "/" + suffix).encode()) for arg in commands
               for suffix in ("bench_long.py", "sp4/bench_long.py")):
            return "benchmark"
        ppid = next(l.split()[1] for l in (p/"status").read_text().splitlines() if l.startswith("PPid:"))
        if b"gpu_guardian.py" in (Path("/proc")/ppid/"cmdline").read_bytes():
            return "guardian"
    except (OSError,StopIteration):
        return "unidentified"
    return "other"


while not (root/"finish-sampling").exists():
    row = {"utc":time.time()}
    try:
        cards = query("gpu", "index,uuid,memory.used,utilization.gpu,clocks.current.sm")
        apps = query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
        row["devices"] = [dict(pair=pairs[i], rank=int(i)%2, memory_mib=int(mem),
                               util=int(util), sm_mhz=int(clock),
                               processes=[[process_role(pid),int(used)] for uid,pid,used in apps if uid==uuid])
                          for i,uuid,mem,util,clock in cards]
    except Exception as exc:
        row["error"] = type(exc).__name__
    print(json.dumps(row, separators=(",", ":")), flush=True)
    time.sleep(5)
