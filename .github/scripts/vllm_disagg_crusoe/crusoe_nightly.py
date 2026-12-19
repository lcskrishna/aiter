#!/usr/bin/env python3
"""Run vLLM disagg smoke cases on Crusoe with the night's AITER, from a host outside the cluster.

    crusoe_nightly.py [--case NAME[,NAME...]] [--dry-run] [--collect JOB]

vllm-disagg-ci-smoke-workflow.yaml's jobs, in order. Crusoe's login nodes take
only interactive ssh sessions, so every step feeds a script to one. A run brings
three checkouts on Crusoe up to date: AITER's main with its submodules (the code
under test), this branch (for build_overlay.sh and run_case.sh) and the Crusoe
vLLM harness. It takes the vLLM and router images that the vLLM nightly pinned
most recently, so the two runs differ only in AITER, builds the overlay in that
vLLM image with build_overlay.sh (once per AITER commit and image) and then,
case by case, waits until the user's Spur jobs leave room in the node budget,
submits the case's command from the harness's pipeline-disagg.yaml with
run_case.sh, polls the scheduler until the job ends and reads the gsm8k verdict
from its log. Each case gets its own copy of the overlay, as in the workflow.
Results go to <runs>/<IST date>/summary.md and result.json. --dry-run stops
before the build; --collect reads the verdict of a job that already ran.

Environment (defaults in parentheses):
  AITER_DI_HOST       the login node (USER@crs-spur.crusoe.amd.com)
  AITER_DI_SSH_KEY    ssh identity (~/.ssh/id_ed25519)
  AITER_DI_ROOT       working folder on Crusoe (/shared_nfs/USER/aiter-di)
  AITER_DI_SOURCE     AITER repository and branch under test (https://github.com/ROCm/aiter.git main)
  AITER_DI_SCRIPTS    this repository and branch (https://github.com/lcskrishna/aiter.git csrikris-crusoe)
  AITER_DI_HARNESS    the vLLM harness (https://github.com/lcskrishna/vllm.git csrikris-crusoe)
  AITER_DI_RUNS       local results directory (~/work/dist-inf-work/runs/aiter)
  AITER_DI_VLLM_RUNS  the vLLM nightly's runs, for its pinned images (~/work/dist-inf-work/runs)
  AITER_DI_MAX_NODES  node budget across all the user's Spur jobs (3)
  AITER_DI_EXCLUDE    nodes no job may get, comma-separated (none)
  SLURM_ACCOUNT, SLURM_PARTITION, SLURM_QOS: for the build job (amd-aifw-di,
                      amd-aig-sw-shared, amd-aifw-di-qos); the cases take crusoe.env's
"""
import argparse
import base64
import fcntl
import getpass
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
HOST = os.environ.get("AITER_DI_HOST") or f"{getpass.getuser()}@crs-spur.crusoe.amd.com"
SPUR_USER = HOST.rpartition("@")[0] or getpass.getuser()
SSH_KEY = os.path.expanduser(os.environ.get("AITER_DI_SSH_KEY", "~/.ssh/id_ed25519"))
ROOT = os.environ.get("AITER_DI_ROOT") or f"/shared_nfs/{SPUR_USER}/aiter-di"
SOURCE_URL, SOURCE_REF = os.environ.get("AITER_DI_SOURCE", "https://github.com/ROCm/aiter.git main").split()
SCRIPTS_URL, SCRIPTS_REF = os.environ.get(
    "AITER_DI_SCRIPTS", "https://github.com/lcskrishna/aiter.git csrikris-crusoe").split()
HARNESS_URL, HARNESS_REF = os.environ.get(
    "AITER_DI_HARNESS", "https://github.com/lcskrishna/vllm.git csrikris-crusoe").split()
RUNS = Path(os.path.expanduser(os.environ.get("AITER_DI_RUNS", "~/work/dist-inf-work/runs/aiter")))
VLLM_RUNS = Path(os.path.expanduser(os.environ.get("AITER_DI_VLLM_RUNS", "~/work/dist-inf-work/runs")))
MAX_NODES = int(os.environ.get("AITER_DI_MAX_NODES", "3"))
EXCLUDE = os.environ.get("AITER_DI_EXCLUDE", "")
BUILD_SBATCH = {k: os.environ.get(k, v) for k, v in {
    "SLURM_ACCOUNT": "amd-aifw-di", "SLURM_PARTITION": "amd-aig-sw-shared", "SLURM_QOS": "amd-aifw-di-qos"}.items()}
SRC = f"{ROOT}/aiter-main"
SCRIPTS = f"{ROOT}/aiter/.github/scripts/vllm_disagg_crusoe"
HARNESS = f"{ROOT}/vllm"
LOGS = f"{ROOT}/logs"
POLL_S = 120
BUDGET_TIMEOUT_S = 6 * 3600
BUILD_TIMEOUT_S = 2 * 3600
JOB_TIMEOUT_S = 5 * 3600
CASE_TIME_LIMIT = "04:00:00"

# Cases run by default. The model and topology pick a vllm-router MoRIIO case from
# pipeline-disagg.yaml, as the workflow's case filters do; MODEL_DIR is where
# Crusoe keeps the model.
DSV4_PRO = "/mnt/hf_cache/models--deepseek-ai--DeepSeek-V4-Pro"
CASES = {
    "dsv4-pro-1p1d-tp8": {"model": "DeepSeek-V4-Pro", "topology": "1P1D-TP8", "nodes": 2, "model_dir": DSV4_PRO},
    "dsv4-pro-2p2d-ep16": {"model": "DeepSeek-V4-Pro", "topology": "2P2D-EP16", "nodes": 4, "model_dir": DSV4_PRO},
}
# The workflow's topology names, from a step label's shape and parallelism.
LABEL_RE = re.compile(r"-PD-(\d+P\d+D)-([A-Z]+\d+(?:/DP\d+)?)-")
PARALLEL = {"TP8": "TP8", "EP8/DP8": "EP8", "EP16/DP16": "EP16"}


def say(msg):
    print(f"{datetime.now(IST):%F %T} aiter-di: {msg}", flush=True)


def ssh(body, timeout=300):
    """Run body with bash in an interactive session on the login node; its output, or None."""
    b64 = base64.b64encode(body.encode()).decode()
    tmp = f"{ROOT}/tmp"
    script = ("stty -echo; export TERM=dumb PAGER=cat PS1= PS2=; unset PROMPT_COMMAND\n"
              # Past 64 KiB bash spools a heredoc to TMPDIR; the login node's disk can be full.
              f"mkdir -p {tmp} 2>/dev/null && export TMPDIR={tmp}\n"
              "echo; echo \"@@BEG\"\"IN\"; bash -c \"$(base64 -d <<'@@B64'\n"
              + "".join(b64[i:i + 76] + "\n" for i in range(0, len(b64), 76))
              + "@@B64\n)\" < /dev/null; echo; echo \"@@EN\"\"D\"; exit\n")
    argv = ["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
            "-i", SSH_KEY, "-o", "IdentitiesOnly=yes", HOST]
    try:
        p = subprocess.run(argv, input=script.encode(), capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", p.stdout.decode(errors="replace").replace("\r", ""))
    m = re.search(r"@@BEGIN\n(.*)@@END", out, re.S)
    return m.group(1) if m else None


def queued_jobs():
    """{job id: nodes} for the user's Spur jobs, running or pending; None if squeue failed."""
    out = ssh(f"echo MX_SQ_BEGIN; timeout 30 squeue -u {SPUR_USER} -h -o '%i %D'; echo \"MX_SQ_END rc=$?\"\n")
    m = re.search(r"MX_SQ_BEGIN\n(.*?)MX_SQ_END rc=(\d+)", out or "", re.S)
    if not m or m.group(2) != "0":
        return None
    return {f[0]: int(f[1]) for f in (line.split() for line in m.group(1).splitlines()) if len(f) == 2 and f[1].isdigit()}


def wait_for_room(nodes):
    """Until the job fits in the budget, or, for one bigger than the budget, until the user holds no nodes."""
    deadline, last = time.time() + BUDGET_TIMEOUT_S, None
    while time.time() < deadline:
        jobs = queued_jobs()
        held = None if jobs is None else sum(jobs.values())
        if held is not None and (held + nodes <= MAX_NODES or (nodes > MAX_NODES and held == 0)):
            return True
        if held != last:
            say(f"waiting: your Spur jobs hold {'?' if held is None else held} node(s); the job needs {nodes} of {MAX_NODES}")
            last = held
        time.sleep(POLL_S)
    return False


def wait_for_job(job, timeout):
    """True once the job leaves the queue; past timeout it is cancelled and this is False."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        jobs = queued_jobs()
        if jobs is not None and job not in jobs:
            return True
        time.sleep(POLL_S)
    ssh(f"scancel {job}\n", timeout=60)
    return False


def sync(path, url, ref, submodules=False):
    """Shell lines that clone or update a shallow checkout of ref at path and print its commit."""
    lines = (f"[ -d {path}/.git ] || git clone -q --depth 1 -b {ref} {url} {path}\n"
             f"git -C {path} fetch -q --depth 1 origin {ref} && git -C {path} reset -q --hard FETCH_HEAD")
    if submodules:
        lines += (f" && git -C {path} submodule sync -q --recursive"
                  f" && git -C {path} submodule update -q --init --recursive --depth 1 --jobs 4")
    return lines + f" && echo \"MX_COMMIT {path} $(git -C {path} log -1 --format='%H %s')\"\n"


def stage():
    """Update the three checkouts; ({path: (sha, subject)}, pipeline-disagg.yaml's text), or None."""
    pipeline = f"{HARNESS}/.buildkite/amd-disagg/pipeline-disagg.yaml"
    out = ssh(f"mkdir -p {LOGS} {ROOT}/stage {ROOT}/builds {ROOT}/runs\n"
              + sync(SRC, SOURCE_URL, SOURCE_REF, submodules=True) + sync(f"{ROOT}/aiter", SCRIPTS_URL, SCRIPTS_REF)
              + (f"[ -d {HARNESS}/.git ] || {{ git clone -q --depth 1 --filter=blob:none --sparse -b {HARNESS_REF}"
                 f" {HARNESS_URL} {HARNESS} && git -C {HARNESS} sparse-checkout set .buildkite/amd-disagg; }}\n")
              + sync(HARNESS, HARNESS_URL, HARNESS_REF)
              + f"echo MX_PIPELINE_BEGIN; base64 -w 76 {pipeline}; echo MX_PIPELINE_END\n", timeout=1800)
    commits = {p: (sha, subject) for p, sha, subject in re.findall(r"MX_COMMIT (\S+) (\S+) (.*)", out or "")}
    m = re.search(r"MX_PIPELINE_BEGIN\n(.*?)MX_PIPELINE_END", out or "", re.S)
    if len(commits) != 3 or not m:
        return None
    return commits, base64.b64decode("".join(m.group(1).split())).decode()


def pipeline_cases(text):
    """{(MODEL_NAME, topology): command} for the vllm-router MoRIIO steps, as the workflow selects them."""
    cases, label = {}, None
    for line in text.splitlines():
        m = re.match(r'\s*-\s+label:\s+["\'](.+)["\']\s*$', line)
        if m:
            label = m.group(1) if m.group(1).endswith("-vllm-router") else None
            continue
        m = re.match(r"\s*-\s+((?:IMAGE=\S+\s+)?MODEL_NAME=.*run-slurm-disagg-test\.sh)\s*$", line)
        if not m or not label:
            continue
        topology, label = LABEL_RE.search(label), None
        # The run passes the pinned image as IMAGE, so an inline IMAGE= would override it.
        command = re.sub(r"^IMAGE=\S+\s+", "", m.group(1))
        fields = dict(re.findall(r"(?:^|\s)([A-Za-z_]+)=(\S+)", command))
        if (topology and topology.group(2) in PARALLEL
                and fields.get("KV_CONNECTOR", "MoRIIOConnector") == "MoRIIOConnector"):
            cases[(fields.get("MODEL_NAME"), f"{topology.group(1)}-{PARALLEL[topology.group(2)]}")] = command
    return cases


def docker_hub_digest(repo, tag="nightly"):
    """repo:tag pinned to its digest, or the tag itself if Docker Hub doesn't answer."""
    try:
        with urllib.request.urlopen(f"https://hub.docker.com/v2/repositories/{repo}/tags/{tag}", timeout=30) as r:
            return f"{repo}@{json.load(r)['digest']}"
    except Exception as e:
        say(f"WARN: could not resolve {repo}:{tag} ({e}); using the tag")
        return f"{repo}:{tag}"


def pinned_images():
    """(vLLM image, router image, the night that pinned them) from the latest vLLM nightly run."""
    for state in sorted(VLLM_RUNS.glob("20??-??-??/state.json"), reverse=True):
        try:
            images = json.loads(state.read_text()).get("images") or {}
        except (OSError, ValueError):
            continue
        if images.get("vllm") and images.get("router"):
            return images["vllm"], images["router"], state.parent.name
    return docker_hub_digest("vllm/vllm-openai-rocm"), docker_hub_digest("vllm/vllm-router"), None


def build_overlay(sha, image):
    """The overlay's folder for this AITER commit and image, built if need be, or (None, why)."""
    out_dir = f"{ROOT}/builds/{sha[:10]}-{image.rpartition('@sha256:')[2][:8] or 'tag'}"
    have = f"test -f {out_dir}/build-info.txt && test -f {out_dir}/overlay/aiter/__init__.py && echo MX_HAVE\n"
    if "MX_HAVE" in (ssh(have) or ""):
        say(f"overlay {out_dir} is already built")
        return out_dir, None
    if not wait_for_room(1):
        return None, "no room in the node budget for the build"
    opts = [f"--account={BUILD_SBATCH['SLURM_ACCOUNT']}", f"--partition={BUILD_SBATCH['SLURM_PARTITION']}",
            f"--qos={BUILD_SBATCH['SLURM_QOS']}", f"--output={LOGS}/build-%j.out", f"--error={LOGS}/build-%j.err"]
    if EXCLUDE:
        opts.append(f"--exclude={EXCLUDE}")
    out = ssh(f"IMAGE={shlex.quote(image)} AITER_SRC={SRC} OUT={out_dir} sbatch {' '.join(opts)}"
              f" {SCRIPTS}/build_overlay.sh 2>&1 | tail -n 3\n")
    m = re.search(r"Submitted batch job (\d+)", out or "")
    if not m:
        return None, f"build submit failed: {(out or 'ssh failed').strip()[-200:]}"
    say(f"BUILD job={m.group(1)} -> {out_dir}")
    if not wait_for_job(m.group(1), BUILD_TIMEOUT_S):
        return None, f"build job {m.group(1)} cancelled after {BUILD_TIMEOUT_S // 3600} h"
    if "MX_HAVE" not in (ssh(have) or ""):
        return None, f"build job {m.group(1)} made no overlay; see {LOGS}/build-{m.group(1)}.err"
    return out_dir, None


def submit(name, case, command, overlay, images, tag):
    """The case's job id, or (None, the submit output's tail)."""
    case_dir = f"{ROOT}/runs/{tag}/{name}"
    env = {"OVERLAY": f"{case_dir}/overlay", "IMAGE": images[0], "VLLM_ROUTER_IMAGE": images[1],
           "MODEL_DIR": case["model_dir"], "LOG_ROOT": LOGS, "SLURM_LOG_DIR": LOGS,
           "DISAGG_SCRIPTS_STAGE": f"{ROOT}/stage", "SLURM_TIME_LIMIT": CASE_TIME_LIMIT,
           "EXCLUDE_NODES": EXCLUDE, "BUILDKITE_COMMIT": f"aiter-{tag}-{name}"}
    out = ssh(f"rm -rf {case_dir} && mkdir -p {case_dir} && cp -a {overlay}/overlay {case_dir}/ && "
              + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if v)
              + f" bash {SCRIPTS}/run_case.sh {HARNESS} {shlex.quote(command)} 2>&1 | tail -n 20\n", timeout=1200)
    m = re.search(r"submitted job (\d+)", out or "")
    if m:
        return m.group(1), None
    return None, " / ".join(line.strip() for line in (out or "ssh failed").splitlines()[-3:] if line.strip())


def collect(job):
    """The job's scheduler state and gsm8k verdict, from its log on Crusoe."""
    log = f"{LOGS}/vllm-disagg-pd-{job}.log"
    out = ssh(f"timeout 60 sacct -j {job} -X -n --format=State%20,ExitCode,NodeList%80 2>/dev/null"
              " | head -n 1 | sed 's/^/MX_STATE /'\n"
              f"grep -ahE '\\[vllm_disagg\\] (PASS|FAIL):' {log} {LOGS}/{job}/main_NODE0.log 2>/dev/null"
              " | tail -n 1 | sed 's/^/MX_VERDICT /'\n"
              f"grep -rahoE '\"exact_match,(strict-match|flexible-extract)\": [0-9.]+' {LOGS}/{job} 2>/dev/null"
              " | sort -u | sed 's/^/MX_SCORE /'\n", timeout=180) or ""
    m = re.search(r"MX_STATE\s+(\S+)\s+(\S+)\s*(\S*)", out)
    result = {"job": job, "log": log, "state": m.group(1) if m else "unknown",
              "exit_code": m.group(2) if m else "-", "nodes": m.group(3) if m else ""}
    scores = {k: float(v) for k, v in re.findall(r'MX_SCORE "([^"]+)": ([0-9.]+)', out)}
    if scores:
        result["scores"] = scores
    # Each node's lines carry its rank first, e.g. "[0] [vllm_disagg] PASS: ...".
    v = re.search(r"MX_VERDICT .*?\[vllm_disagg\] (PASS|FAIL): (.*)", out)
    if not v:
        result.update(verdict="FAIL", note=f"no gsm8k verdict; scheduler state {result['state']} {result['exit_code']}")
        return result
    result["verdict"] = v.group(1)
    s = re.match(r"(\S+)=([0-9.]+) (?:>=|<) threshold=([0-9.]+)", v.group(2))
    if s:
        result.update(metric=s.group(1), score=float(s.group(2)), threshold=float(s.group(3)))
    if v.group(1) == "FAIL":
        result["note"] = v.group(2).split(" Log: ")[0][:200]
    return result


def write_summary(out_dir, started, staged, images, results, build_note=None):
    commits = staged[0] if staged else {}
    aiter = commits.get(SRC, ("-", ""))
    (out_dir / "result.json").write_text(json.dumps(
        {"started": started, "aiter": {"repo": SOURCE_URL, "ref": SOURCE_REF, "sha": aiter[0], "subject": aiter[1]},
         "scripts": " ".join(commits.get(f"{ROOT}/aiter", ("-", ""))),
         "harness": " ".join(commits.get(HARNESS, ("-", ""))),
         "image": images[0], "router_image": images[1], "images_from": images[2],
         "build_note": build_note, "cases": results}, indent=1) + "\n")
    rows = ["| Case | Job | Result | gsm8k exact_match | Note |", "|---|---|---|---|---|"]
    for r in results:
        score = f"{r['score']:.4f}" if "score" in r else "-"
        rows.append(f"| {r['case']} | {r.get('job') or '-'} | {r['verdict']} | {score} | {r.get('note', '')} |")
    logs = [f"- {r['case']}: `{r['log']}`" for r in results if r.get("log")]
    (out_dir / "summary.md").write_text("\n".join(
        [f"# AITER (nightly) + vLLM (nightly) on Crusoe, run {out_dir.name}", "",
         f"- Started {started} IST; updated {datetime.now(IST):%H:%M} IST.",
         f"- AITER: `{aiter[0][:10]} {aiter[1]}` ({SOURCE_URL} {SOURCE_REF}).",
         f"- Images: `{images[0]}` and `{images[1]}`, as the vLLM nightly of {images[2] or '-'} pinned them.",
         f"- Harness: `{' '.join(commits.get(HARNESS, ('-', '')))}` ({HARNESS_URL} {HARNESS_REF}).",
         *([f"- Build: {build_note}"] if build_note else []), "", *rows, "", "Logs on Crusoe:", *logs, ""]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--case", default=",".join(CASES), help="cases to run, comma-separated")
    p.add_argument("--dry-run", action="store_true", help="stage and pick the images and cases, but build nothing")
    p.add_argument("--collect", metavar="JOB", help="read the verdict of a job that already ran")
    args = p.parse_args()
    names = [c for c in args.case.split(",") if c]
    unknown = [c for c in names if c not in CASES]
    if unknown:
        p.error(f"unknown case(s) {','.join(unknown)}; known: {','.join(CASES)}")
    if args.collect:
        print(json.dumps(collect(args.collect), indent=1))
        return 0

    RUNS.mkdir(parents=True, exist_ok=True)
    lock = open(RUNS / "nightly.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(f"another run holds {RUNS / 'nightly.lock'}; exiting")
        return 1
    started = f"{datetime.now(IST):%F %H:%M}"
    tag = f"{datetime.now(IST):%F}"
    out_dir = RUNS / tag
    out_dir.mkdir(exist_ok=True)
    staged = stage()
    if not staged:
        say(f"ERROR: could not update the checkouts under {ROOT} on {HOST}")
        return 1
    commits, pipeline = staged
    sha = commits[SRC][0]
    images = pinned_images()
    available = pipeline_cases(pipeline)
    commands = {n: available.get((CASES[n]["model"], CASES[n]["topology"])) for n in names}
    say(f"AITER {sha[:10]} {commits[SRC][1]}; images {images[0]} {images[1]} (vLLM nightly {images[2]});"
        f" cases {','.join(names)}")
    def named(n, **result):
        return {"case": n, "model": CASES[n]["model"], "topology": CASES[n]["topology"], **result}

    results = [named(n, verdict="FAIL", note="no such vllm-router MoRIIO case in pipeline-disagg.yaml")
               for n in names if not commands[n]]
    names = [n for n in names if commands[n]]
    if args.dry_run:
        for n in names:
            say(f"dry run: {n} on {CASES[n]['nodes']} nodes: {commands[n]}")
        jobs = queued_jobs()
        say(f"dry run: your Spur jobs hold {'?' if jobs is None else sum(jobs.values())} node(s)")
        return 0

    overlay, build_note = build_overlay(sha, images[0])
    if not overlay:
        say(f"ERROR: {build_note}")
        results += [named(n, verdict="NOT RUN", note=build_note) for n in names]
        names = []
    for n in names:
        case = CASES[n]
        if not wait_for_room(case["nodes"]):
            results.append(named(n, verdict="NOT RUN", note="no room in the node budget"))
        else:
            job, err = submit(n, case, commands[n], overlay, images, tag)
            if not job:
                results.append(named(n, verdict="FAIL", note=f"submit failed: {err}"))
            else:
                say(f"SUBMIT {n} job={job}")
                finished = wait_for_job(job, JOB_TIMEOUT_S)
                result = named(n, **collect(job))
                if not finished:
                    result["note"] = f"cancelled after {JOB_TIMEOUT_S // 3600} h"
                results.append(result)
        r = results[-1]
        say(f"RESULT {n} {r['verdict']} {r.get('score', '')} {r.get('note', '')}")
        write_summary(out_dir, started, staged, images, results, build_note)
    write_summary(out_dir, started, staged, images, results, build_note)
    say(f"DONE: {sum(r['verdict'] == 'PASS' for r in results)} of {len(results)} cases passed; {out_dir / 'summary.md'}")
    return 0 if all(r["verdict"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
