import os
import re
import json
import shlex
import shutil
import subprocess
from datetime import date
from typing import Optional
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ==========================================================
# OMNIHAND TERMINAL CORE v2.2 — PURE TERMINAL EDITION
# Built by AOX Studio | Strictly for AI Model Tool Execution
# ==========================================================

app = FastAPI(title="OmniHand Terminal API", version="2.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_PAYLOAD_MB = 500
FREE_LAUNCH_END = date(2027, 1, 2)
WORKSPACE_ROOT = "/tmp/omnihand_boxes"
USAGE_DB_FILE = "/tmp/omnihand_usage.json"
OWNER_MASTER_KEY = os.getenv("AOX_OWNER_KEY", "AOX-KRONOS-MASTER-2026")

os.makedirs(WORKSPACE_ROOT, exist_ok=True)

BLOCKED_PATTERNS = [
    r"rm\s+-rf\s+/",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r":\(\)\{\s*:\|\:&\s*\};:",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bprintenv\b",
    r"AOX_OWNER_KEY",
]


class ExecRequest(BaseModel):
    user_id: str = "guest_user"
    tier: str = "free"
    action: str = "terminal"    # "terminal" | "github" | "browser" | "reset"
    command: str
    timeout: Optional[int] = 45


def load_usage() -> dict:
    if not os.path.exists(USAGE_DB_FILE):
        return {}
    try:
        with open(USAGE_DB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_usage(data: dict):
    with open(USAGE_DB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f)


def check_and_increment_quota(user_id: str, tier: str, is_owner: bool):
    if is_owner:
        return True, "Owner unlimited mode"

    today_str = str(date.today())
    db = load_usage()
    user_rec = db.get(user_id, {"date": today_str, "runs": 0})

    if user_rec.get("date") != today_str:
        user_rec = {"date": today_str, "runs": 0}

    limit = 30 if date.today() <= FREE_LAUNCH_END else (120 if tier == "pro" else 3)

    if user_rec["runs"] >= limit:
        return False, f"Daily quota ({limit} runs) exceeded. Upgrade via UPI on KRONOS."

    user_rec["runs"] += 1
    db[user_id] = user_rec
    save_usage(db)
    return True, f"Run {user_rec['runs']}/{limit}"


def get_folder_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if os.path.isfile(fp) and not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


def run_shell(sandbox: str, cmd: str, timeout: int, is_owner: bool) -> dict:
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, cmd, re.IGNORECASE):
            return {"status": "blocked", "output": "Security Guard: Restricted system command."}

    if not is_owner and get_folder_mb(sandbox) >= MAX_PAYLOAD_MB:
        return {"status": "oom", "output": f"Out of Memory: {MAX_PAYLOAD_MB} MB workspace cap reached."}

    safe_timeout = max(5, min(int(timeout or 45), 90))

    try:
        res = subprocess.run(
            cmd,
            shell=True,
            cwd=sandbox,
            capture_output=True,
            text=True,
            timeout=safe_timeout,
        )
        used_mb = get_folder_mb(sandbox)
        if not is_owner and used_mb >= MAX_PAYLOAD_MB:
            shutil.rmtree(sandbox, ignore_errors=True)
            os.makedirs(sandbox, exist_ok=True)
            return {
                "status": "oom_wiped",
                "output": f"Out of Memory: Crossed {MAX_PAYLOAD_MB} MB limit. Sandbox auto-wiped.",
            }

        combined = (res.stdout + "\n" + res.stderr).strip()
        return {
            "status": "success" if res.returncode == 0 else "error",
            "exit_code": res.returncode,
            "used_mb": used_mb,
            "output": combined[-4500:] if combined else "(Command completed with no output)",
        }
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "output": f"Stopped: Exceeded {safe_timeout}s execution limit."}


@app.get("/")
def health():
    return {
        "engine": "OmniHand Terminal",
        "version": "2.2",
        "studio": "AOX Studio",
        "actions": ["terminal", "github", "browser", "reset"],
        "guardrail_mb": MAX_PAYLOAD_MB,
        "status": "online",
    }


@app.post("/execute")
def execute_omnihand(req: ExecRequest, x_owner_key: Optional[str] = Header(default=None)):
    is_owner = (x_owner_key == OWNER_MASTER_KEY)
    allowed, msg = check_and_increment_quota(req.user_id, req.tier, is_owner)
    if not allowed:
        raise HTTPException(status_code=429, detail=msg)

    safe_uid = re.sub(r"[^a-zA-Z0-9_-]", "_", req.user_id)
    sandbox = os.path.join(WORKSPACE_ROOT, safe_uid)
    os.makedirs(sandbox, exist_ok=True)

    if req.action == "reset":
        shutil.rmtree(sandbox, ignore_errors=True)
        os.makedirs(sandbox, exist_ok=True)
        return {"status": "reset", "quota": msg, "output": "Sandbox wiped clean (0 MB)."}

    if req.action == "github":
        repo = req.command.strip()
        if not repo.startswith("https://github.com/"):
            return {"status": "error", "output": "Provide a valid https://github.com/... URL."}
        raw_name = repo.rstrip("/").split("/")[-1].replace(".git", "")
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name) or "repo"
        cmd = f"rm -rf {shlex.quote(safe_name)} && git clone --depth 1 {shlex.quote(repo)} {shlex.quote(safe_name)}"
        out = run_shell(sandbox, cmd, req.timeout, is_owner)
        out["quota"] = msg
        return out

    if req.action == "browser":
        url = req.command.strip()
        if not (url.startswith("http://") or url.startswith("https://")):
            return {"status": "error", "output": "URL must start with http:// or https://"}
        py_code = (
            "import urllib.request, re\n"
            f"req = urllib.request.Request({url!r}, headers={{'User-Agent': 'Mozilla/5.0'}})\n"
            "html = urllib.request.urlopen(req, timeout=15).read().decode('utf-8', 'ignore')\n"
            "m = re.search(r'<title[^>]*>(.*?)</title>', html, re.I | re.S)\n"
            "print('PAGE_TITLE:', m.group(1).strip() if m else 'No Title')\n"
        )
        out = run_shell(sandbox, f"python3 -c {shlex.quote(py_code)}", req.timeout, is_owner)
        out["quota"] = msg
        return out

    out = run_shell(sandbox, req.command, req.timeout, is_owner)
    out["quota"] = msg
    return out


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
