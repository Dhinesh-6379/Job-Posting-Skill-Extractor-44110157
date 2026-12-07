"""Test runner. Usage (from project root):
   python tests/run_tests.py --offline            # verifier tests, no API key needed
   python tests/run_tests.py --live --prompt v1   # real Groq calls (needs GROQ_API_KEY)
   python tests/run_tests.py --live --prompt v2   # re-test after the prompt change
Results are stored in tests/results.json and rendered into test-log.md.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import skill_core as core  # noqa: E402

RESULTS = ROOT / "tests" / "results.json"
LOG = ROOT / "test-log.md"

# ---- Offline: feed fake "LLM output" through the verification check ----
# (name, description, fake_llm_skills, expected_kept, expected_dropped)
OFFLINE = [
    ("Synonym JS -> JavaScript", "Need strong JS and React skills.", ["JS", "React"], ["JavaScript", "React"], []),
    ("Synonym ML -> Machine Learning", "Experience in ML and Python.", ["ml", "python"], ["Machine Learning", "Python"], []),
    ("Hallucinated skill dropped", "We use Python daily.", ["Python", "Kubernetes"], ["Python"], ["Kubernetes"]),
    ("Pandas inferred from Python dropped", "Must know Python.", ["Python", "Pandas"], ["Python"], ["Pandas"]),
    ("Very short description", "Analyst needed. Know SQL.", ["SQL", "Excel"], ["SQL"], ["Excel"]),
    ("Bullet-point description", "Requirements:\n• Docker\n• K8s\n• AWS", ["Docker", "Kubernetes", "AWS"], ["Docker", "Kubernetes", "AWS"], []),
    ("Plural / hyphen forms", "Build REST APIs; strong problem-solving.", ["REST APIs", "Problem Solving"], ["REST APIs", "Problem Solving"], []),
    ("Case-sensitive short alias (Go vs go)", "We want you to go beyond.", ["Go"], [], ["Go"]),
    ("Duplicate skills after normalisation", "JS and JavaScript expertise.", ["JS", "JavaScript", "javascript"], ["JavaScript"], []),
    ("Symbols: C++ / Node.js", "Experience with C++ and Node.js.", ["C++", "Node.js"], ["C++", "Node.js"], []),
    ("Postgres -> PostgreSQL", "Postgres administration.", ["PostgreSQL"], ["PostgreSQL"], []),
    ("JSON parsing: fenced output", None, None, None, None),
]

# ---- Live: (name, description, must_include, must_not_include) ----
LIVE = [
    ("Prose, mixed skills", "We need a Data Analyst skilled in SQL, Excel and Power BI with strong communication skills.", ["SQL", "Excel", "Power BI", "Communication"], ["Python"]),
    ("Synonym JS", "Looking for a frontend dev with JS, React and CSS experience.", ["JavaScript", "React", "CSS"], []),
    ("Synonym ML", "Applied ML engineer; Python and PyTorch required.", ["Machine Learning", "Python", "PyTorch"], []),
    ("Synonym K8s + AWS", "Deploy on K8s running in Amazon Web Services using Terraform.", ["Kubernetes", "AWS", "Terraform"], []),
    ("Very short description", "Analyst needed. Must know SQL.", ["SQL"], ["Python", "Excel"]),
    ("Bullet-point format", "Requirements:\n• Java\n• Spring Boot\n• Postgres\n• Docker\nGood to have:\n• teamwork", ["Java", "Spring Boot", "PostgreSQL", "Docker", "Teamwork"], ["Kubernetes"]),
    ("No skills mentioned", "Join our friendly company in Pune. Great culture and free lunch.", [], ["Python", "SQL"]),
    ("Only soft skills", "We value leadership, teamwork and time management.", ["Leadership", "Teamwork", "Time Management"], ["Python"]),
    ("Do not infer Pandas", "Must be strong in Python for data work.", ["Python"], ["Pandas", "NumPy"]),
    ("Symbols in names", "Strong Node.js and CI/CD pipeline experience on Linux.", ["Node.js", "CI/CD", "Linux"], []),
    ("Role title is not a skill source", "Data Scientist wanted. Strong statistics background.", ["Statistics"], ["Machine Learning", "Python"]),
    ("Agile + JIRA", "Work in Agile teams using JIRA for requirements gathering.", ["Agile", "JIRA", "Requirements Gathering"], []),
]


def run_offline():
    out = []
    for name, desc, fake, exp_kept, exp_drop in OFFLINE:
        if desc is None:  # parser test
            try:
                got = core.parse_skill_json('```json\n{"skills": ["SQL", "Excel"]}\n```')
                ok = got == ["SQL", "Excel"]
                detail = f"parsed={got}"
            except core.ExtractionError as e:
                ok, detail = False, str(e)
            bad = False
            try:
                core.parse_skill_json("sorry, no idea")
            except core.ExtractionError:
                bad = True
            out.append({"name": name + " + invalid output rejected", "pass": ok and bad, "detail": detail})
            continue
        kept, dropped = core.clean_and_verify(fake, desc)
        ok = sorted(kept) == sorted(exp_kept) and sorted(dropped) == sorted(exp_drop)
        out.append({"name": name, "pass": ok, "detail": f"kept={kept} dropped={dropped}"})
    return out


def run_live(prompt):
    from dotenv import load_dotenv
    from groq import Groq
    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY not set (use .env).")
    client = Groq(api_key=key)
    out, raw_total, dropped_total = [], 0, 0
    for name, desc, must, must_not in LIVE:
        try:
            kept, dropped, n_raw = core.extract_skills(client, desc, prompt_name=f"extract_skills_{prompt}")
        except core.ExtractionError as e:
            out.append({"name": name, "pass": False, "detail": f"ERROR {e}"})
            continue
        raw_total += n_raw
        dropped_total += len(dropped)
        missing = [m for m in must if m not in kept]
        forbidden = [m for m in must_not if m in kept]
        out.append({"name": name, "pass": not missing and not forbidden,
                    "detail": f"kept={kept} dropped={dropped} missing={missing} forbidden={forbidden}"})
    return {"cases": out, "raw_total": raw_total, "dropped_total": dropped_total}


def table(cases):
    lines = ["| # | Test | Result | Detail |", "|---|------|--------|--------|"]
    for i, c in enumerate(cases, 1):
        d = c["detail"].replace("|", "/").replace("\n", " ")
        lines.append(f"| {i} | {c['name']} | {'PASS' if c['pass'] else 'FAIL'} | `{d}` |")
    p = sum(c["pass"] for c in cases)
    return "\n".join(lines) + f"\n\n**{p}/{len(cases)} passed.**\n"


def render(res):
    md = ["# Test Log", "",
          "Generated by `python tests/run_tests.py`. Results below are real runs only; sections without a run say so.", ""]
    md += ["## A. Verification-check tests (offline, no LLM)", ""]
    md += [table(res["offline"]) if "offline" in res else "_Not run yet._\n"]
    for v in ("v1", "v2"):
        title = {"v1": "baseline prompt (`extract_skills_v1`)", "v2": "improved prompt (`extract_skills_v2`)"}[v]
        md += [f"## B-{v}. Live Groq extraction - {title}", ""]
        if v in res:
            r = res[v]
            md.append(table(r["cases"]))
            md.append(f"Verification check dropped **{r['dropped_total']} of {r['raw_total']}** skills returned by the LLM.\n")
        else:
            md.append("_Not run yet. Run `python tests/run_tests.py --live --prompt " + v + "` with GROQ_API_KEY set._\n")
    if "v1" in res and "v2" in res:
        p1 = sum(c["pass"] for c in res["v1"]["cases"])
        p2 = sum(c["pass"] for c in res["v2"]["cases"])
        d1, d2 = res["v1"]["dropped_total"], res["v2"]["dropped_total"]
        md += ["## C. Prompt change and honest result", "",
               "**Change (only one):** v2 adds rules - list only explicitly written skills, do not infer from the title, "
               "do not add related technologies.", "",
               f"- Tests passed: v1 = {p1}/{len(res['v1']['cases'])}, v2 = {p2}/{len(res['v2']['cases'])}",
               f"- Skills dropped by the check: v1 = {d1}, v2 = {d2} (fewer drops = fewer hallucinations reaching the check)",
               "- Conclusion: _write your honest conclusion here (did it help, stay the same, or hurt?)_", ""]
    LOG.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    if a.offline or not a.live:
        res["offline"] = run_offline()
    if a.live:
        res[a.prompt] = run_live(a.prompt)
    RESULTS.write_text(json.dumps(res, indent=1))
    render(res)
    print(LOG.read_text())
