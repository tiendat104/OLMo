"""Summarise an ETD training log: step, loss, speed, pace and ETA.

Called by scripts/watch_etd_k4.sh; standard library only, so it runs under any python3 and does not
need the torch environment. Works on any log in this repo's console format
(`[step=N/M,epoch=E]` followed by indented `name=value` metric lines), so it also reads the ETD-k2
logs and the offline-wandb output.log files.

  python3 scripts/_etd_k4_progress.py running/ETD_k4_npu_seg1.log [target_step]

The target step is read from the runner's own header line ("stop_at: 3000") when present; the
argument is only the fallback.
"""
import re, sys, os, time, datetime as dt

TS   = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
STEP = re.compile(r"\[step=(\d+)/(\d+),epoch=(\d+)\]")
LOSS = re.compile(r"train/CrossEntropyLoss=([\d.,naife+-]+)")
TPS  = re.compile(r"throughput/device/tokens_per_second=([\d.,]+)")
GN   = re.compile(r"optim/total_grad_norm=([\d.,naife+-]+)")
TARG = re.compile(r"stop_at:\s*(\d+)")
RESUME = re.compile(r"Setting load path to local checkpoint (\S+)")

def num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return float("nan")

def main(path, target_default=3000):
    steps = []          # (step, epoch, time, loss, tps, grad_norm)
    target, resumes, maxsteps = None, [], None
    cur = None
    with open(path, errors="replace") as f:
        for line in f:
            if target is None:
                m = TARG.search(line)
                if m:
                    target = int(m.group(1))
            m = RESUME.search(line)
            if m:
                resumes.append(m.group(1))
            m = STEP.search(line)
            if m:
                if cur:
                    steps.append(cur)
                t = TS.match(line)
                maxsteps = int(m.group(2))
                cur = [int(m.group(1)), int(m.group(3)),
                       dt.datetime.strptime(t.group(1), "%Y-%m-%d %H:%M:%S") if t else None,
                       float("nan"), float("nan"), float("nan")]
                continue
            if cur:
                for rx, idx in ((LOSS, 3), (TPS, 4), (GN, 5)):
                    m = rx.search(line)
                    if m:
                        cur[idx] = num(m.group(1))
    if cur:
        steps.append(cur)

    if not steps:
        print(f"= {path}: no training steps logged yet (still loading the checkpoint?)")
        return 1

    target = target or target_default
    last = steps[-1]
    age = (time.time() - os.path.getmtime(path)) / 60.0

    print(f"= log:    {path}")
    print(f"= written {age:.1f} min ago" + ("   <-- STALLED? nothing for over 15 min" if age > 15 else ""))
    if resumes:
        print(f"= resumed from {resumes[-1]}" + (f" ({len(resumes)} resumes in this log)" if len(resumes) > 1 else ""))

    done = last[0]
    pct = 100.0 * done / target if target else float("nan")
    print(f"= step    {done}/{maxsteps}   target {target}   {pct:.1f}% of target")

    win = [s for s in steps[-50:] if s[2]]
    losses = [s[3] for s in win if s[3] == s[3]]
    lmean = sum(losses) / len(losses) if losses else float("nan")
    print(f"= loss    {last[3]:.4f}   mean over last {len(losses)} logged steps {lmean:.4f}"
          f"   grad norm {last[5]:.3f}")
    if last[4] == last[4]:
        print(f"= speed   {last[4]:,.0f} tok/s per device")

    if len(win) >= 2 and win[-1][0] > win[0][0]:
        secs = (win[-1][2] - win[0][2]).total_seconds()
        pace = secs / (win[-1][0] - win[0][0])
        left = max(target - done, 0)
        eta = dt.datetime.now() + dt.timedelta(seconds=pace * left)
        d, h = divmod(int(pace * left) // 3600, 24)
        print(f"= pace    {pace:.0f} s/step over the last {win[-1][0]-win[0][0]} steps"
              f"   ({86400/pace:.0f} steps/day)")
        print(f"= ETA     step {target} at {eta:%Y-%m-%d %H:%M}  (in {d}d {h}h)   {left} steps to go")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000))
