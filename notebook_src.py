# %% [markdown]
# # How much of a speech-to-text leaderboard is real?
#
# **A statistical re-reading of VoiceCodeBench, using only what its authors published.**
#
# VoiceCodeBench (dataset by Besimple AI, public leaderboard by Openbenchmarks) asks a practical question: when someone says an email address,
# a phone number or a file path out loud, does a speech-to-text system write it down exactly? It has 300 recordings, 1,482
# details to capture and, in its October 2026 release, 23 systems. The authors publish, for every system and every recording,
# what the system wrote and whether each detail was judged correct.
#
# That per-recording data supports questions a ranked table cannot answer:
#
# 1. Which gaps between systems are real, and which are noise?
# 2. Does the same vendor lose accuracy when it moves from batch to streaming, the mode a live voice agent has to use?
# 3. Where do the failures come from: the system, the kind of detail, the recording, or the speaker?
# 4. How far can the published numbers themselves be trusted?
#
# **Which data.** The benchmark's results exist in three public versions, and they are not the same. The dataset on Hugging
# Face was last updated on 9 October 2026 and holds 23 systems; it is the newest per-recording data, and everything below is
# computed from it. The GitHub repository that the public leaderboard page links to dates from 8 August 2026 and holds 17
# systems. The leaderboard page itself shows a third set of numbers. Section 3.2 works out how the three relate, and section
# 7.8 measures the difference.
#
# No model or vendor API is called anywhere in this notebook. It is laid out as a pipeline, and each layer ends with a short
# check so that a number further down can be traced back to the files it came from:
#
# | Layer | Section |
# |---|---|
# | Collection | 2 |
# | Validation | 3 |
# | Pre-processing | 4 |
# | Normalisation | 5 |
# | Exploration | 6 |
# | Analysis, charts and observations | 7 |
# | Limits | 8 |

# %% [markdown]
# ## 1. Setup

# %%
import collections
import csv
import datetime
import hashlib
import io
import json
import platform
import re
import subprocess
import urllib.request
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
from IPython.display import Markdown, display
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import vcb_utils as U

SEED = 20261223
rng = np.random.default_rng(SEED)
ROOT = Path.cwd()
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
for p in (RAW, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)
get_ipython().run_line_magic("matplotlib", "inline")   # show each chart under its cell
U.style()
pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_colwidth", 80)
print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Collection
#
# Everything comes from two public repositories, each pinned to one revision so the numbers cannot drift. Each file is
# downloaded once, then checked against the hash its host records for it at that revision. A file that fails the check stops
# the notebook.

# %%
# Source 1: the dataset as its authors last released it (Hugging Face, 9 October 2026). 23 systems. Everything is analysed from here.
HF_REPO = "besimple-ai/voice-code-bench"
HF_REV = "8edfa398aa5575816d940793e4e2b8c6430184da"
HF_WANTED = re.compile(r"^(baselines/predictions/.+\.json|baselines/results\.csv|baselines/paper_results\.csv|data/metadata\.jsonl|audit/verifier_audit_samples\.csv|README\.md|LICENSE)$")
# Source 2: the Openbenchmarks repository that the public leaderboard page links to (GitHub, 8 August 2026). 17 systems.
# Used only to compare the two releases and to read the table behind the leaderboard page (sections 3.2 and 7.8).
GH_REPO = "openbenchmarks-labs/voice-code-bench"
GH_COMMIT = "ee178c2b47b221de3f159719dbaea3fbd06159c3"
GH_WANTED = re.compile(r"^(baselines/predictions/.+\.json|baselines/results\.csv|paper/voice-code-bench\.tex)$")
HF, GH = RAW / "hf", RAW / "github"


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "voicecode-errorbars-notebook"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def cached_json(name, url):
    f = RAW / name
    if not f.exists():
        f.write_bytes(fetch(url))
    return json.loads(f.read_text())


def collect(source, folder, path, url, expected, kind):
    local = folder / path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(fetch(url))
    data = local.read_bytes()
    got = hashlib.sha256(data).hexdigest() if kind == "sha256" else U.git_blob_sha(data)
    return {"source": source, "file": path, "bytes": len(data), "hash": expected[:12], "hash kind": kind, "verified": got == expected}


rows = []
for folder in ["", "baselines", "baselines/predictions", "data", "audit"]:
    listing = cached_json(f"_hf_tree_{folder.replace('/', '_') or 'root'}.json", f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{HF_REV}/{folder}")
    for e in listing:
        if e["type"] == "file" and HF_WANTED.match(e["path"]):
            # Hugging Face records git's own blob hash for ordinary files, and a SHA-256 of the content for large ones.
            expected, kind = (e["lfs"]["oid"], "sha256") if "lfs" in e else (e["oid"], "git blob")
            rows.append(collect("Hugging Face", HF, e["path"], f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REV}/{e['path']}", expected, kind))
for e in cached_json("_gh_tree.json", f"https://api.github.com/repos/{GH_REPO}/git/trees/{GH_COMMIT}?recursive=1")["tree"]:
    if e["type"] == "blob" and GH_WANTED.match(e["path"]):
        rows.append(collect("GitHub", GH, e["path"], f"https://raw.githubusercontent.com/{GH_REPO}/{GH_COMMIT}/{e['path']}", e["sha"], "git blob"))
manifest = pd.DataFrame(rows).sort_values(["source", "file"]).reset_index(drop=True)
manifest.to_csv(OUT / "manifest.csv", index=False)
assert manifest.verified.all(), "a downloaded file does not match its pinned revision"
print(f"{len(manifest)} files, {manifest.bytes.sum() / 1e6:.1f} MB, all verified: {int((manifest.source == 'Hugging Face').sum())} against Hugging Face revision {HF_REV[:12]}, "
      f"{int((manifest.source == 'GitHub').sum())} against GitHub commit {GH_COMMIT[:12]}")
manifest

# %% [markdown]
# **Is this still the newest data?** The two revisions above are pinned, so the numbers below never change. This cell asks
# each host, when the notebook runs, whether anything newer has been published since. It does not change what is analysed.

# %%
def head_of(url, pick):
    try:
        return pick(json.loads(fetch(url)))
    except Exception as e:                      # offline, or the host is rate-limiting: say so and carry on
        return f"could not check ({type(e).__name__})"


hf_head = head_of(f"https://huggingface.co/api/datasets/{HF_REPO}", lambda d: d["sha"])
gh_head = head_of(f"https://api.github.com/repos/{GH_REPO}/commits?per_page=1", lambda d: d[0]["sha"])
print("checked on", datetime.date.today().isoformat())
print("Hugging Face: newest revision", hf_head[:12], "| pinned", HF_REV[:12], "| pinned is the newest:", hf_head == HF_REV)
print("GitHub:       newest commit  ", gh_head[:12], "| pinned", GH_COMMIT[:12], "| pinned is the newest:", gh_head == GH_COMMIT)

# %% [markdown]
# **What each file is**
#
# Hugging Face, the October release, analysed throughout:
#
# - `data/metadata.jsonl`: one line per recording. The script that was read out, the details to capture (each with its spoken
#   form and its exact written form), the speaker's accent, sex and age band, and audio quality measurements.
# - `baselines/predictions/<system>.json`: one file per system. For each recording, the transcript the system produced and a
#   verdict for every detail (`present` true or false, with the evidence and the reason). The verdicts were made by a language
#   model acting as judge, which the authors call the verifier.
# - `baselines/results.csv`: the authors' summary table for this release. `baselines/paper_results.csv` is the frozen
#   12-system table from their paper.
# - `audit/verifier_audit_samples.csv`: 200 judge verdicts that a person re-checked.
# - `README.md`: quoted headline numbers and the stated limits of the dataset.
#
# GitHub, the August release, used only for comparison:
#
# - `baselines/predictions/<system>.json`: the same kind of file for the 17 systems of that release.
# - `baselines/results.csv`: the table that the public leaderboard page shows.
# - `paper/voice-code-bench.tex`: the source of the authors' paper, quoted where this notebook relies on what it says.

# %% [markdown]
# ## 3. Validation
#
# Before any analysis, the files are checked against themselves and against each other. Every check prints what it found.
# The point is to learn where the data can be trusted before leaning on it.

# %%
meta_rows = [json.loads(l) for l in (HF / "data" / "metadata.jsonl").read_text().splitlines() if l.strip()]
meta = {r["audio_id"]: r for r in meta_rows}
raw_preds = {p.stem: json.loads(p.read_text()) for p in sorted((HF / "baselines" / "predictions").glob("*.json"))}        # October release, analysed below
gh_preds = {p.stem: json.loads(p.read_text()) for p in sorted((GH / "baselines" / "predictions").glob("*.json"))}         # August release, for comparison only
NSYS = len(raw_preds)

checks = []


def check(name, passed, detail=""):
    checks.append({"check": name, "result": "pass" if passed else "FAIL", "detail": detail})


n_ent = sum(len(r["entities"]) for r in meta_rows)
check("300 recordings, unique ids", len(meta) == 300 == len(meta_rows), f"{len(meta)} ids")
check("1,482 details in the metadata", n_ent == 1482, f"{n_ent}")
check("entity_count field matches the entity list", all(r["entity_count"] == len(r["entities"]) for r in meta_rows))
check("26 kinds of detail", len({e["type"] for r in meta_rows for e in r["entities"]}) == 26)
check("85 speakers", len({r["speaker"]["id"] for r in meta_rows}) == 85)
check("no missing transcript, accent, duration or noise figure",
      all(r["transcripts"]["acoustic"] and r["speaker"]["accent"] and r["duration"] > 0 and r["audio_quality"]["snr_db"] is not None for r in meta_rows))
check("23 system files in the October release, 17 in the August one", NSYS == 23 and len(gh_preds) == 17, f"{NSYS} and {len(gh_preds)}")

align_problems, nonbool = [], 0
for s, d in raw_preds.items():
    ids = [it["audio_id"] for it in d["items"]]
    if sorted(ids) != sorted(meta):
        align_problems.append((s, "recording ids differ"))
    for it in d["items"]:
        gold = meta[it["audio_id"]]["entities"]
        ms = sorted(it["entity_matches"], key=lambda m: m["target_index"])
        if [m["target_index"] for m in ms] != list(range(len(gold))):
            align_problems.append((s, it["audio_id"], "target indexes"))
        for m, g in zip(ms, gold):
            nonbool += not isinstance(m["present"], bool)
            if m["type"] != g["type"] or m["canonical"] != g["canonical"]:
                align_problems.append((s, it["audio_id"], m["target_index"]))
check("every system covers the same 300 recordings and the same details as the metadata", not align_problems, f"{len(align_problems)} problems")
check("every verdict is a plain true or false", nonbool == 0, f"{nonbool} others")
agg_ok = all(sum(all(m["present"] for m in it["entity_matches"]) for it in d["items"]) == d["aggregate"]["task_success_count"]
             and sum(m["present"] for it in d["items"] for m in it["entity_matches"]) == d["aggregate"]["present_entity_count"] for d in raw_preds.values())
check("recomputed totals equal the totals stored inside each file", agg_ok)
judges = {(d["run_metadata"]["entity_verifier"]["provider"], d["run_metadata"]["entity_verifier"]["model"]) for d in raw_preds.values()}
check(f"one judge for all {NSYS} systems", len(judges) == 1, str(judges))
common = sorted(set(raw_preds) & set(gh_preds))
same_items = all([(it["audio_id"], it["model_transcript"], [m["present"] for m in it["entity_matches"]]) for it in raw_preds[s]["items"]]
                 == [(it["audio_id"], it["model_transcript"], [m["present"] for m in it["entity_matches"]]) for it in gh_preds[s]["items"]] for s in common)
check(f"the {len(common)} systems present in both releases have identical transcripts and verdicts", same_items)
print("only in the October release:", sorted(set(raw_preds) - set(gh_preds)))
print("only in the August release: ", sorted(set(gh_preds) - set(raw_preds)))
pd.DataFrame(checks)

# %% [markdown]
# ### 3.1 Is each transcript complete?
#
# A system that returns half a transcript will fail most details for a reason that has nothing to do with how well it hears.
# Comparing each transcript's word count with the script that was read gives a quick coverage figure. The script spells things
# out ("T A R A dot V O S S at"), so a system that writes `tara.voss@` uses fewer words and lands a little under 1.0. A ratio
# under 0.5 is the warning sign.

# %%
ref_words = {a: len(r["transcripts"]["acoustic"].split()) for a, r in meta.items()}
cov = []
for s, d in raw_preds.items():
    ratio = np.array([len(it["model_transcript"].split()) / ref_words[it["audio_id"]] for it in d["items"]])
    cov.append({"system": s, "mode": d["run_metadata"]["mode"], "run date": d["run_metadata"]["evaluation_date"], "words vs script (median)": round(float(np.median(ratio)), 2),
                "recordings under half length": int((ratio < 0.5).sum()), "empty": int(sum(not it["model_transcript"].strip() for it in d["items"]))})
coverage = pd.DataFrame(cov).sort_values("words vs script (median)")
coverage.to_csv(OUT / "coverage.csv", index=False)
coverage

# %%
# One run stands out. If its transcripts stop early, details near the end of a recording should be lost far more often
# than details near the start. The same vendor's batch run is the comparison.
def spoken_third(rec_id, idx):
    """Which third of the script a detail is spoken in (0, 1 or 2), from where its spoken form sits in the script."""
    script, said = meta[rec_id]["transcripts"]["acoustic"], meta[rec_id]["entities"][idx]["acoustic"]
    return min(2, int(3 * (script.find(said) + len(said) / 2) / len(script)))


def by_position(system):
    got = collections.defaultdict(list)
    for it in raw_preds[system]["items"]:
        for m in it["entity_matches"]:
            got[spoken_third(it["audio_id"], m["target_index"])].append(m["present"])
    return [float(np.mean(got[t])) for t in range(3)]


def same_start(a, b, n_words=8):
    """Share of recordings where the two systems' transcripts begin with the same words (letters and digits only)."""
    ta = {it["audio_id"]: U.norm_alnum(" ".join(it["model_transcript"].split()[:n_words])) for it in raw_preds[a]["items"]}
    tb = {it["audio_id"]: U.norm_alnum(" ".join(it["model_transcript"].split()[:n_words])) for it in raw_preds[b]["items"]}
    return float(np.mean([ta[k][:20] == tb[k][:20] for k in ta]))


pos = pd.DataFrame({s: by_position(s) for s in ["inworld_stt_1", "inworld_stt_1_streaming", "deepgram_nova3", "deepgram_nova3_streaming"]},
                   index=["spoken in the first third", "middle third", "last third"]).T
assert all(r["transcripts"]["acoustic"].find(e["acoustic"]) >= 0 for r in meta_rows for e in r["entities"]), "a spoken form is missing from its script"
print("capture rate by where the detail is spoken in the script:")
print(pos.round(3))
print(f"\nInworld streaming and batch transcripts open with the same words in {same_start('inworld_stt_1', 'inworld_stt_1_streaming'):.0%} of recordings")
# Roughly when does each streaming transcript stop? Share of the script's words that were written, times the recording's length.
cut = np.array([len(it["model_transcript"].split()) / ref_words[it["audio_id"]] * meta[it["audio_id"]]["duration"] for it in raw_preds["inworld_stt_1_streaming"]["items"]])
dur = np.array([r["duration"] for r in meta_rows])
print(f"Inworld streaming, estimated point where the transcript stops: median {np.median(cut):.0f} s, middle half {np.percentile(cut, 25):.0f} to {np.percentile(cut, 75):.0f} s, "
      f"95th percentile {np.percentile(cut, 95):.0f} s; the recordings themselves run {dur.min():.0f} to {dur.max():.0f} s")

# %% [markdown]
# ### 3.2 Do the published versions of the score agree?
#
# The headline score, task success, is published in several places: inside the per-recording files of each release, in the
# README, in each release's summary table, and on the public leaderboard page. They should tell one story. The checks below
# take them one at a time.

# %%
# (a) The October release against itself: the per-recording files, the README text and its summary table.
readme = (HF / "README.md").read_text()
readme_flat = re.sub(r"\s+", " ", readme)
readme_tsr = {m.group(1): float(m.group(2)) / 100 for m in re.finditer(r"`([a-z0-9_]+)` scores[^`]*?([\d.]+)% TSR", readme_flat)}
hf_table = {r["Model"]: float(r["TSR"]) for r in csv.DictReader(io.StringIO((HF / "baselines" / "results.csv").read_text()))}
recon_hf = pd.DataFrame([{"system": s, "from files": d["aggregate"]["task_success_rate"], "README": readme_tsr.get(s), "summary table": hf_table.get(s)} for s, d in raw_preds.items()])
print("October release")
print("  README figures that match the files to 0.1 point:", int((recon_hf["README"].sub(recon_hf["from files"]).abs() < 0.0006).sum()), "of", int(recon_hf["README"].notna().sum()))
print("  summary-table rows within 0.1 point of the files:", int((recon_hf["summary table"].sub(recon_hf["from files"]).abs() < 0.0011).sum()), "of", int(recon_hf["summary table"].notna().sum()))
print("  what its README says about the top:", re.search(r"The strongest baselines? by TSR[^.]*\.\d%\.", readme_flat).group(0))

# (b) The August release: its per-recording files against its summary table.
table = {r["Model"]: float(r["TSR"]) for r in csv.DictReader(io.StringIO((GH / "baselines" / "results.csv").read_text()))}
recon = pd.DataFrame([{"system": s, "from files": d["aggregate"]["task_success_rate"], "summary table": table.get(s)} for s, d in gh_preds.items()])
recon["table minus files"] = recon["summary table"] - recon["from files"]
recon = recon.sort_values("from files", ascending=False).reset_index(drop=True)
recon.to_csv(OUT / "reconciliation.csv", index=False)
print("August release")
print("  summary-table rows within 0.1 point of the files:", int((recon["table minus files"].abs() < 0.0011).sum()), "of", int(recon["summary table"].notna().sum()))
print("  in the table but with no per-recording file:", sorted(set(table) - set(gh_preds)), "| file with no table row:", sorted(set(gh_preds) - set(table)))

# (c) The public leaderboard page. It is a web page, so it is recorded here by hand and not downloaded.
SITE = {"url": "https://openbenchmarks.com/structured-speech-to-text-benchmark", "read on": "2026-12-26", "page says it was updated": "Aug 7, 2026",
        "page says about the judge": "2026 Q3 snapshot: 17 systems (batch + streaming) ... all re-verified with gpt-5.6-sol"}
SITE_TSR = {"deepgram_nova3": 71.0, "elevenlabs_scribe_v2": 68.0, "deepgram_nova3_streaming": 61.0, "elevenlabs_scribe_v2_realtime_streaming": 59.0, "google_cloud_chirp_3": 58.0,
            "openai_gpt_realtime_whisper_streaming": 57.3, "google_cloud_chirp_3_streaming": 56.3, "modal_inkling": 54.7, "openai_gpt_4o_transcribe": 54.0, "whisper_large_v3": 53.3,
            "assemblyai_universal_3_5_pro": 50.3, "inworld_stt_1": 48.3, "modal_nvidia_parakeet_tdt_0_6b_v3": 39.3, "amazon_transcribe_streaming": 35.0,
            "modal_meta_omniasr_llm_unlimited_7b_v2": 32.7, "assemblyai_universal_3_pro_streaming": 24.7, "inworld_stt_1_streaming": 7.3}
print("Leaderboard page, as read on", SITE["read on"])
print("  rows equal to the August summary table after rounding:", sum(abs(table[s] * 100 - v) < 0.051 for s, v in SITE_TSR.items()), "of", len(SITE_TSR))

# (d) Open reports on the GitHub repository, also recorded by hand. Read on 26 December 2026; none had a reply from the maintainers.
REPO_NOTES = {"issue 1 (17 Nov 2026)": "figure commands fail because the AssemblyAI batch row has one id in results.csv and another in the code and paper",
              "issue 4 (28 Nov 2026)": "the released predictions cannot reproduce results.csv; they were judged by gpt-5.5 and the published scores differ by up to 12.7 points",
              "pull request 5 (29 Nov 2026, not merged)": "proposed fix for Inworld streaming transcripts being cut at the first turn",
              "issue 8 (14 Dec 2026)": "results.csv cannot be rebuilt from the prediction files, for task success and for word error rate"}
print("Open reports on the GitHub repository (summarised):")
for k_, v_ in REPO_NOTES.items():
    print(f"  {k_}: {v_}")
recon.round(3)

# %%
# What the two repositories say about where the versions come from (two small calls to the public GitHub API, cached).
commits = cached_json("_commits.json", f"https://api.github.com/repos/{GH_REPO}/commits?per_page=20")
pinned = cached_json("_commit_pinned.json", f"https://api.github.com/repos/{GH_REPO}/commits/{GH_COMMIT}")
print("commits in the GitHub repository:")
for c in commits:
    print("  ", c["sha"][:8], c["commit"]["committer"]["date"][:10], c["commit"]["message"].splitlines()[0])
changed = pd.DataFrame([{"file": f["filename"], "status": f["status"], "added": f["additions"], "removed": f["deletions"]} for f in pinned["files"]])
print(f"\nfiles touched by the pinned commit {GH_COMMIT[:8]}: {len(changed)}; per-recording prediction files among them: {int(changed.file.str.contains('baselines/predictions/').sum())}")
print("judge recorded inside the August per-recording files: ", sorted({d["run_metadata"]["entity_verifier"]["model"] for d in gh_preds.values()}))
print("judge recorded inside the October per-recording files:", sorted({d["run_metadata"]["entity_verifier"]["model"] for d in raw_preds.values()}))
print("run dates in the October files:", pd.Series([d["run_metadata"]["evaluation_date"] for d in raw_preds.values()]).value_counts().sort_index().to_dict())
print("what the October README says about its judge:")
for line in sorted({l.strip() for l in readme.splitlines() if "openai_gpt_5_5_v1" in l and "--" not in l}):
    print("   ", line)
print(f"\nAssemblyAI batch: August table row assemblyai_universal_3_5_pro {table.get('assemblyai_universal_3_5_pro'):.4f}; August file assemblyai_universal_3_pro "
      f"{gh_preds['assemblyai_universal_3_pro']['aggregate']['task_success_rate']:.4f}; October file assemblyai_universal_3_5_pro {raw_preds['assemblyai_universal_3_5_pro']['aggregate']['task_success_rate']:.4f}")
changed[~changed.file.str.contains("tests/")]

# %% [markdown]
# **Observations**
#
# - The October release is consistent with itself. All twelve structural checks pass, every file matches its pinned revision, and the totals recomputed here equal the totals stored inside each file. All 15 figures quoted in its README match the files, and so do all 23 rows of its summary table.
# - It is also the newest. When this notebook was last run, on 26 December 2026, both pinned revisions were the latest on their hosts.
# - The two releases agree where they overlap. Twelve systems appear in both, and their transcripts and verdicts are identical. The October release retires five systems (OpenAI GPT-4o Transcribe, OpenAI Realtime Whisper, Meta omniASR and both AssemblyAI Universal-3 Pro entries, whose files it keeps in an archive folder) and adds eleven, run between 1 September and 9 October 2026.
# - Inworld's streaming transcripts end early. They are a median 37% of the script's length, and 231 of 300 are under half. They open with the same words as the batch run in 88% of recordings. Capture is 58% for details spoken in the first third of the script, 21% in the middle third and 0% in the last third, while the batch run is flat at 80% to 87%. The point where each transcript stops is estimated at a median of 27 seconds, with three quarters stopping by 30 seconds, in recordings that run 35 to 123 seconds.
# - That truncation looks like the benchmark's adapter, not the model. An open pull request on the GitHub repository (number 5, not merged when read) traces it to the adapter returning after the speaker's first turn. The row's 6.3% is kept in the leaderboard and pairwise tables and left out of every pooled analysis, which use the 22 complete systems.
# - The public leaderboard does not match the published verdicts. The page's 17 rows are the August summary table, row for row. That table matches none of its 16 comparable rows in the August per-recording files, with differences from minus 8.3 to plus 12.7 points.
# - This is already known. Two open issues on the GitHub repository, numbers 4 and 8, report it. Neither had a reply when read on 26 December 2026.
# - The page says its numbers were re-verified with a newer judge, gpt-5.6-sol, while every per-recording file in both releases records gpt-5.5. The judge is not the whole difference, though: section 7.8 shows that the leaderboard's word error rate, which involves no judge, also differs from the published transcripts. The leaderboard comes from a separate run whose transcripts and verdicts are in neither repository, so its numbers cannot be recomputed from what is published.
# - The leaderboard also has a row, AssemblyAI Universal 3.5 Pro, for which the August repository has no prediction file at all.
# - Everything below uses the October per-recording files, because they are the newest version that can be checked detail by detail. Section 7.8 comes back to the leaderboard.

# %% [markdown]
# ### 3.3 What the authors' paper says about method
#
# Four later sections rely on statements in the paper, so the sentences are pulled from its source here.

# %%
paper = re.sub(r"\s+", " ", (GH / "paper" / "voice-code-bench.tex").read_text().replace("\\%", "%"))
for label_, pat in [("streaming protocol (used in 7.3)", r"Batch systems transcribe[^.]*\.[^.]*\.[^.]*\."),
                    ("intervals (used in 7.1)", r"Overall confidence intervals are calculated[^.]*\.[^.]*\."),
                    ("what the judge is asked (used in 7.4)", r"Entity extraction asks whether[^.]*\.[^.]*\."),
                    ("speakers (used in 7.7)", r"Expanded speaker coverage[^.]*\.")]:
    hit = re.search(pat, paper)
    print(f"{label_}:\n   {hit.group(0) if hit else 'NOT FOUND'}\n")

# %% [markdown]
# ## 4. Pre-processing
#
# The nested files are flattened into three tidy tables that every later step reads from:
#
# - `systems`: one row per system, with a clean vendor name, model name and mode.
# - `clips`: one row per recording, with speaker and audio fields and a few derived ones.
# - `ent`: one row per system, recording and detail (23 x 1,482 = 34,086 rows), with the judge's verdict and the transcript.

# %%
VENDOR = [("amazon", "Amazon"), ("assemblyai", "AssemblyAI"), ("cartesia", "Cartesia"), ("deepgram", "Deepgram"), ("elevenlabs", "ElevenLabs"), ("google", "Google"),
          ("inworld", "Inworld"), ("meta", "Meta"), ("mistral", "Mistral"), ("modal_inkling", "Thinking Machines"), ("modal_meta", "Meta"), ("modal_nvidia", "NVIDIA"),
          ("openai", "OpenAI"), ("whisper", "OpenAI (open weights)"), ("xai", "xAI")]
PRETTY = {"deepgram_nova3": "Deepgram Nova-3", "deepgram_nova3_streaming": "Deepgram Nova-3", "elevenlabs_scribe_v2": "ElevenLabs Scribe v2",
          "elevenlabs_scribe_v2_realtime_streaming": "ElevenLabs Scribe v2 Realtime", "google_cloud_chirp_3": "Google Chirp 3", "google_cloud_chirp_3_streaming": "Google Chirp 3",
          "openai_gpt_4o_transcribe": "OpenAI GPT-4o Transcribe", "openai_gpt_realtime_whisper_streaming": "OpenAI Realtime Whisper", "whisper_large_v3": "Whisper large-v3",
          "assemblyai_universal_3_pro": "AssemblyAI Universal-3 Pro", "assemblyai_universal_3_pro_streaming": "AssemblyAI Universal-3 Pro", "modal_inkling": "Inkling",
          "inworld_stt_1": "Inworld STT-1", "inworld_stt_1_streaming": "Inworld STT-1", "modal_nvidia_parakeet_tdt_0_6b_v3": "NVIDIA Parakeet TDT 0.6B v3",
          "amazon_transcribe_streaming": "Amazon Transcribe", "modal_meta_omniasr_llm_unlimited_7b_v2": "Meta omniASR LLM 7B v2",
          "assemblyai_universal_3_5_pro": "AssemblyAI Universal-3.5 Pro", "assemblyai_universal_3_6_pro_streaming": "AssemblyAI Universal-3.6 Pro",
          "cartesia_ink_2_streaming": "Cartesia Ink 2", "meta_muse_voice_transcribe_1_0": "Meta Muse Voice Transcribe 1.0", "meta_muse_voice_transcribe_1_0_streaming": "Meta Muse Voice Transcribe 1.0",
          "mistral_voxtral_mini_transcribe_2": "Mistral Voxtral Mini Transcribe 2", "mistral_voxtral_mini_transcribe_realtime_streaming": "Mistral Voxtral Mini Realtime",
          "openai_gpt_live_transcribe_streaming": "OpenAI GPT Live Transcribe", "openai_gpt_transcribe": "OpenAI GPT Transcribe",
          "xai_grok_voice_transcribe_2_0": "xAI Grok Voice Transcribe 2.0", "xai_grok_voice_transcribe_2_0_streaming": "xAI Grok Voice Transcribe 2.0"}
gh_label = {s: PRETTY[s] + " (" + d["run_metadata"]["mode"] + ")" for s, d in gh_preds.items()}          # labels for the August systems, used in 7.8
systems = pd.DataFrame([{"system": s, "vendor": next(v for k, v in VENDOR if s.startswith(k)), "name": PRETTY[s], "mode": d["run_metadata"]["mode"],
                         "model": d["run_metadata"]["model"], "run_date": d["run_metadata"]["evaluation_date"]} for s, d in raw_preds.items()]).set_index("system")
systems["label"] = systems["name"] + " (" + systems["mode"] + ")"

US_REGIONAL = {"american_new_york", "american_southern", "american_midwest", "american_california"}
ACCENT_GROUP = {"american_general": "US general", **{a: "US regional" for a in US_REGIONAL}, "british_rp": "British/Canadian", "british_northern": "British/Canadian",
                "canadian": "British/Canadian", "neutral": "Labelled neutral"}
clips = pd.DataFrame([{"rec": r["audio_id"], "speaker": r["speaker"]["id"], "accent": r["speaker"]["accent"], "sex": r["speaker"]["sex"], "age": r["speaker"]["age_bucket"],
                       "domain": r["domain"], "scenario": r["scenario"], "difficulty": r["difficulty"], "duration_s": r["duration"], "snr_db": r["audio_quality"]["snr_db"],
                       "loudness_lufs": r["audio_quality"]["loudness_lufs"], "n_details": len(r["entities"]), "script_words": ref_words[r["audio_id"]]} for r in meta_rows]).set_index("rec")
clips["accent_group"] = clips.accent.map(ACCENT_GROUP).fillna("Other accents")
clips["words_per_min"] = clips.script_words / clips.duration_s * 60
two_labels = clips.groupby("speaker").accent.nunique()
print("speakers carrying more than one accent label:", {sp: sorted(clips[clips.speaker == sp].accent.unique()) for sp in two_labels[two_labels > 1].index})

FAMILY = {"email_address": "Web and code strings", "url": "Web and code strings", "file_path": "Web and code strings", "command": "Web and code strings",
          "cli_flag": "Web and code strings", "environment_variable": "Web and code strings", "code_symbol": "Web and code strings", "ip_address": "Web and code strings",
          "port_number": "Web and code strings", "version": "Web and code strings",
          "postal_address": "Names and places", "person_or_team_name": "Names and places", "domain_term": "Names and places",
          "spelled_sequence": "Names and places", "acronym_or_initialism": "Names and places",
          "reference_id": "Codes and IDs", "product_code": "Codes and IDs", "account_or_record_number": "Codes and IDs", "phone_number": "Codes and IDs", "phone_extension": "Codes and IDs",
          "currency_amount": "Numbers, dates and amounts", "percentage": "Numbers, dates and amounts", "measurement": "Numbers, dates and amounts",
          "plain_number": "Numbers, dates and amounts", "date": "Numbers, dates and amounts", "time": "Numbers, dates and amounts"}
recs = []
for s, d in raw_preds.items():
    for it in d["items"]:
        gold = meta[it["audio_id"]]["entities"]
        for mm in it["entity_matches"]:
            g = gold[mm["target_index"]]
            recs.append((s, it["audio_id"], mm["target_index"], g["type"], g["canonical"], g["acoustic"], bool(mm["present"]), mm.get("evidence") or ""))
ent = pd.DataFrame(recs, columns=["system", "rec", "idx", "etype", "canonical", "acoustic", "correct", "evidence"])
ent["family"] = ent.etype.map(FAMILY)
ent = ent.join(systems[["vendor", "mode"]], on="system").join(clips[["speaker", "accent", "accent_group", "difficulty", "domain", "snr_db", "n_details", "words_per_min"]], on="rec")
transcripts = pd.DataFrame([(s, it["audio_id"], it["model_transcript"]) for s, d in raw_preds.items() for it in d["items"]], columns=["system", "rec", "transcript"]).set_index(["system", "rec"])

assert ent.family.notna().all() and len(ent) == NSYS * 1482
COMPLETE = [s for s in raw_preds if s != "inworld_stt_1_streaming"]      # the systems with whole transcripts (section 3.1)
success = ent.groupby(["system", "rec"]).correct.all().unstack("system")      # recording x system, True when every detail is right
hits = ent.groupby(["system", "rec"]).correct.sum().unstack("system")
ORDER = success.mean().sort_values(ascending=False).index.tolist()
print("systems", systems.shape, "| clips", clips.shape, "| ent", ent.shape, "| success matrix", success.shape)
systems.loc[ORDER, ["vendor", "name", "mode", "model", "run_date"]]

# %% [markdown]
# **Two definitions used from here on.** *Task success* for a recording means every detail in it was judged correct; it is
# the benchmark's headline score (TSR). *Capture rate* is the share of individual details judged correct (CTEM in the paper).
# A recording with seven details is harder to get fully right than one with three, so the two scores can tell different stories.

# %% [markdown]
# ## 5. Normalisation
#
# Three kinds of normalisation are needed, and each exists for a stated reason.
#
# **5.1 Labels.** Fifteen accent labels, several with one or two speakers, are folded into five groups; 26 kinds of detail are
# folded into four families. The raw labels are kept alongside, so nothing is lost.
#
# **5.2 Text.** To compare what a system wrote with the exact written form, both strings go through the same steps: Unicode
# folding, case folding, whitespace collapsing. Two stricter views are built on top: `tight` removes all spaces, and `alnum`
# keeps only letters and digits, so that `212-555-0100` and `(212) 555 0100` compare equal.
#
# **5.3 Numbers.** Signal-to-noise ratio, speaking rate and duration are put on a common scale (z-scores) for the model in
# section 7.7, after a look at their distributions for outliers.

# %%
examples = ["  Tara.Voss@BeSimple.AI ", "src / billing / ledger.test.ts", "(212) 555\u20110100", "Unit L4, Tucson, AZ 85701"]
pd.DataFrame({"raw": examples, "basic": [U.norm_basic(x) for x in examples], "tight": [U.norm_tight(x) for x in examples], "alnum": [U.norm_alnum(x) for x in examples]})

# %% [markdown]
# With that in place, a second, mechanical measure can be computed without any judge: is the benchmark's written form
# present in the transcript? `written` asks for the same characters in the same order, ignoring upper and lower case and
# ignoring spaces next to punctuation. A space between two letters or digits is required, so the spelled sequence
# `E V A N` does not match the word `evan`. A match that is part of a longer token does not count: `27859` inside `427859`,
# or `payroll` inside `payroll_runs`. A stricter variant, `written_cs`, also requires upper and lower case to match.
#
# This measure has a ceiling well below 100%, and that has to be stated before it is used. Many of the benchmark's written
# forms are conventions that no transcript produces, such as `8:30-9:15 PM ET` or `ext4821`. So the cell below also marks
# each detail as *attainable* when at least one of the 22 complete systems produced its written form, and later sections
# use the measure only on attainable details.

# %%
t_basic = {k: U.norm_basic(v) for k, v in transcripts.transcript.items()}
patterns = {c: U.written_pattern(c) for c in ent.canonical.unique()}
ent["written"] = [bool(patterns[c].search(t_basic[(s_, r_)])) for c, s_, r_ in zip(ent.canonical, ent.system, ent.rec)]
t_case = {k: U.norm_basic(v, fold=False) for k, v in transcripts.transcript.items()}                 # the same test with upper and lower case kept
patterns_cs = {c: U.written_pattern(c, fold=False) for c in ent.canonical.unique()}
ent["written_cs"] = [bool(patterns_cs[c].search(t_case[(s_, r_)])) for c, s_, r_ in zip(ent.canonical, ent.system, ent.rec)]
e_complete = ent[ent.system.isin(COMPLETE)]
attainable = e_complete.groupby(["rec", "idx"]).written.any().rename("attainable")
ent = ent.join(attainable, on=["rec", "idx"])
e_complete = ent[ent.system.isin(COMPLETE)]
agree = pd.crosstab(e_complete.correct, e_complete.written, rownames=["judge says correct"], colnames=["written form in transcript"])
print(len(COMPLETE), "complete systems,", len(e_complete), "verdicts")
print(agree)
n_att = int(attainable.sum())
print(f"\ndetails whose written form appears in at least one system's transcript, ignoring case (attainable): {n_att} of {len(attainable)} ({n_att / len(attainable):.0%})")
by_kind = e_complete[e_complete.correct].groupby("etype").written.mean().sort_values()
print("among verdicts judged correct, share with the written form present, lowest five kinds:", by_kind.head(5).round(2).to_dict())
print("highest five kinds:", by_kind.tail(5).round(2).to_dict())
print(f"of the matches that ignore case, share that also match upper and lower case exactly: {e_complete[e_complete.written].written_cs.mean():.0%}")

# %%
WORD_LIST = Path("/usr/share/dict/words")      # Debian's `wamerican` list, installed by the Dockerfile
assert WORD_LIST.exists(), "the word list is missing; this flag would silently mark every word"
words = set(w.strip().lower() for w in WORD_LIST.read_text().splitlines() if w.strip())


def unusual_words(acoustic):
    """Whole spoken words in a detail that the word list does not contain (also trying one plural 's' removed)."""
    return [w for w in U.spoken_words(acoustic) if w not in words and w.removesuffix("s") not in words]


gold = ent.drop_duplicates(["rec", "idx"])[["rec", "idx", "etype", "family", "canonical", "acoustic"]].copy()
gold["unusual"] = gold.acoustic.map(unusual_words)
gold["has_unusual_word"] = gold.unusual.map(bool)
ent = ent.merge(gold[["rec", "idx", "has_unusual_word"]], on=["rec", "idx"])
print(f"word list: {len(words):,} entries | details containing a spoken word outside it: {int(gold.has_unusual_word.sum())} of {len(gold)}")
print("most common out-of-list words:", collections.Counter(w for ws in gold.unusual for w in ws).most_common(14))
print("share of each kind that is flagged, top six:", gold.groupby("etype").has_unusual_word.mean().sort_values(ascending=False).head(6).round(2).to_dict())
gold[gold.has_unusual_word].sample(8, random_state=SEED)[["etype", "canonical", "unusual"]]

# %%
num = clips[["snr_db", "words_per_min", "duration_s", "n_details"]]
for c in ["snr_db", "words_per_min", "duration_s"]:
    clips[c + "_z"] = (clips[c] - clips[c].mean()) / clips[c].std()
desc = num.describe().T[["mean", "std", "min", "50%", "max"]].round(1)
desc["beyond 3 SD"] = [(np.abs((num[c] - num[c].mean()) / num[c].std()) > 3).sum() for c in num]
desc

# %% [markdown]
# **Observations**
#
# - The written-form measure has a ceiling of 84%: for 241 of the 1,482 details, no system's transcript contains the benchmark's written form. Among verdicts the judge accepted, the written form is present for under 1% of times and postal addresses and 2% of phone extensions, because forms like `8:30-9:15 PM ET` are conventions. A missing written form therefore does not mean the transcript held a spoken form, and the measure is only used on the 1,241 attainable details from here on.
# - Across the 22 complete systems the judge accepted 28,028 verdicts. In 12,285 of them the written form is in the transcript, and in 15,743 it is not.
# - Case matters little overall: 92% of the matches also match upper and lower case exactly. It matters a great deal for a few systems, which section 7.4 shows.
# - The reverse is rare: the written form is present but judged wrong in 7 of 12,292 cases (0.06%). Section 7.9 lists them.
# - The out-of-list flag marks 198 details, and it is a blunt instrument. Its most common hits are ordinary technical words (config, json, auth, kubectl) alongside coined names (harborwyn, greyhaven) and `besimple`, the name of the benchmark's co-author company. It flags every URL, 64% of commands and 62% of postal addresses, so it is tangled up with the kind of detail. Section 7.5 deals with that.
# - The audio is clean throughout. The lowest signal-to-noise ratio is 36.5 dB. A few recordings sit beyond three standard deviations on one measure (4 on noise, all on the clean side; 5 on length; 1 on speaking rate) and none was removed. This benchmark cannot say anything about noisy conditions.

# %% [markdown]
# ## 6. Exploration: what is in the benchmark
#
# Before comparing systems, a look at the test itself. Any conclusion about speakers or kinds of detail is limited by how
# many of each the benchmark contains.

# %%
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6))
ax = axes[0, 0]
c = clips.n_details.value_counts().sort_index()
ax.bar(c.index, c.values, color=U.BATCH, width=0.7)
ax.set_title("Details per recording"); ax.set_xlabel("Details to capture"); ax.set_ylabel("Recordings"); U.tidy(ax, "y")
ax = axes[0, 1]
ax.hist(clips.duration_s, bins=24, color=U.BATCH, edgecolor=U.SURFACE)
ax.set_title("Recording length"); ax.set_xlabel("Seconds"); ax.set_ylabel("Recordings"); U.tidy(ax, "y")
ax = axes[1, 0]
g = clips.groupby("accent_group").agg(recordings=("speaker", "size"), speakers=("speaker", "nunique")).sort_values("recordings")
ax.barh(g.index, g.recordings, color=U.BATCH, height=0.6)
for y, (r, sp) in enumerate(zip(g.recordings, g.speakers)):
    ax.text(r + 3, y, f"{r} recordings, {sp} speakers", va="center", color=U.INK, fontsize=9)
ax.set_xlim(0, 345); ax.set_title("Who is speaking"); ax.set_xlabel("Recordings"); U.tidy(ax, "x")
ax = axes[1, 1]
f = gold.family.value_counts().sort_values()
ax.barh(f.index, f.values, color=U.BATCH, height=0.6)
for y, v in enumerate(f.values):
    ax.text(v + 8, y, str(v), va="center", color=U.INK, fontsize=9)
ax.set_xlim(0, 620); ax.set_title("What they are asked to capture"); ax.set_xlabel("Details"); U.tidy(ax, "x")
fig.tight_layout(); fig.savefig(FIG / "fig0_composition.png"); plt.show()
print(clips.groupby("difficulty").agg(recordings=("speaker", "size"), details=("n_details", "mean"), seconds=("duration_s", "mean")).round(1))
print("\nrecordings per speaker:", clips.speaker.value_counts().describe()[["min", "50%", "max"]].to_dict())

# %% [markdown]
# **Observations**
#
# - Recordings ask for very different amounts. They hold 3 to 8 details each, and the 63 "stress" recordings average 7.3 against 3.0 for the 30 "light" ones. Task success needs every detail right, so the number of details alone moves a recording's odds.
# - The speaker pool is narrow. There are 85 speakers with a median of 4 recordings each. 183 of the 300 recordings are general American. Every accent label outside the US, Britain and Canada adds up to 31 recordings from 10 speakers. One speaker carries two labels (general American and Midwest), so the speaker counts by group add to 86.
# - The details split into 427 web and code strings, 400 numbers, dates and amounts, 395 codes and IDs, and 260 names and places.

# %% [markdown]
# ## 7. Analysis
#
# Each part below asks one question, shows the numbers and a chart, and ends with what can and cannot be said.
#
# ### 7.1 The leaderboard, with its uncertainty
#
# Task success is a proportion out of 300, so it comes with a margin. The Wilson interval is used, the same one the paper
# reports for its overall figures (section 3.3).

# %%
N = len(success)
board = pd.DataFrame({"label": systems.label, "mode": systems["mode"], "right": success.sum(), "task success": success.mean(),
                      "capture rate": hits.sum() / clips.n_details.sum()}).loc[ORDER]
board["low"], board["high"] = zip(*[U.wilson(int(k), N) for k in board.right])
board["half-width"] = (board.high - board.low) / 2
COL = {s: (U.BATCH if systems.loc[s, "mode"] == "batch" else U.STREAM) for s in ORDER}
MK = {s: ("o" if systems.loc[s, "mode"] == "batch" else "s") for s in ORDER}
MODE_LEGEND = [Line2D([], [], marker="o", color=U.BATCH, lw=0, ms=8, label="Batch"), Line2D([], [], marker="s", color=U.STREAM, lw=0, ms=8, label="Streaming")]

fig, ax = plt.subplots(figsize=(8.6, 8.0))
for y, s in enumerate(ORDER):
    ax.plot([board.low[s], board.high[s]], [y, y], color=COL[s], lw=2, solid_capstyle="round")
    ax.plot(board["task success"][s], y, MK[s], color=COL[s], ms=8, mec=U.SURFACE, mew=1.5)
ax.set_yticks(range(len(ORDER)), board.label); ax.invert_yaxis(); ax.set_xlim(0, 0.8); U.pct_axis(ax); U.tidy(ax)
ax.set_xlabel("Recordings with every detail captured correctly (of 300), with 95% interval")
ax.set_title("Most neighbours on the board have overlapping intervals"); ax.legend(handles=MODE_LEGEND, frameon=False, loc="lower right")
fig.savefig(FIG / "fig1_leaderboard.png"); plt.show()
board.to_csv(OUT / "leaderboard.csv")
print(f"typical margin: plus or minus {board['half-width'].median() * 100:.1f} points")
# Recordings from one speaker are not fully independent. How much wider is the margin if speakers are resampled instead?
rng_x = np.random.default_rng(SEED + 1)          # separate stream for the checks added after review
spk_of = clips.loc[success.index, "speaker"]
SP = success[ORDER].astype(float).groupby(spk_of.values).sum().to_numpy()
SN = success[ORDER].groupby(spk_of.values).size().to_numpy()
BSP = rng_x.integers(0, len(SN), size=(4000, len(SN)))
se_speaker = (SP[BSP].sum(1) / SN[BSP].sum(1)[:, None]).std(0)
se_binom = np.sqrt(board["task success"] * (1 - board["task success"]) / N).to_numpy()
print(f"speaker-resampled margin against the binomial one: median ratio {np.median(se_speaker / se_binom):.2f}, largest {np.max(se_speaker / se_binom):.2f}")
board[["label", "right", "task success", "low", "high", "capture rate"]].round(3)

# %% [markdown]
# **Observations**
#
# - On 300 recordings each score carries a margin of about plus or minus 5.6 points. Most neighbours on the board are 0 to 4 points apart, so their intervals overlap. The exception is the last place, which is clear of everything above it.
# - These margins treat recordings as independent. Resampling speakers instead widens them by about 7% at the median and 19% at most, which does not change the picture.
# - Two systems share first place with 206 of 300 recordings (68.7%): OpenAI GPT Live Transcribe, a streaming system, and Deepgram Nova-3 in batch. ElevenLabs Scribe v2 is three recordings behind at 203. Even at the top, about one recording in three has at least one detail wrong.
# - The second score does not settle the order either. On capture rate OpenAI GPT Live Transcribe is at 91.8%, ElevenLabs at 91.6% and Deepgram at 90.9%, all inside each other's margins.
# - The authors say as much. The October README calls the top two "tied at 68.7%", and the leaderboard page describes its own top two as statistically tied. Section 7.2 measures how far down the board that goes.

# %% [markdown]
# ### 7.2 Which gaps hold up?
#
# Overlapping intervals are a rough guide. All 23 systems heard the same 300 recordings, so a sharper test is available:
# for each pair of systems, count the recordings where one succeeded and the other failed, in each direction, and ask whether
# that split could be chance (exact McNemar test). With 253 pairs some will look significant by luck, so the p-values are
# adjusted with Holm's method.

# %%
S = success[ORDER].to_numpy()
pairs = list(combinations(range(len(ORDER)), 2))
raw_p = np.array([U.mcnemar_exact(int((S[:, i] & ~S[:, j]).sum()), int((~S[:, i] & S[:, j]).sum())) for i, j in pairs])
adj_p = U.holm(raw_p)
bh_p = U.benjamini_hochberg(raw_p)
sep = np.zeros((len(ORDER), len(ORDER)), dtype=bool)
for (i, j), p in zip(pairs, adj_p):
    sep[i, j] = sep[j, i] = p < 0.05
n_tied = int((adj_p >= 0.05).sum())
ties = pd.DataFrame({"label": board.label.values, "task success": board["task success"].round(3).values,
                     "tied with (ranks)": [", ".join(str(j + 1) for j in range(len(ORDER)) if j != i and not sep[i, j]) or "none" for i in range(len(ORDER))]},
                    index=pd.RangeIndex(1, len(ORDER) + 1, name="rank"))
ties.to_csv(OUT / "ties.csv")

fig, ax = plt.subplots(figsize=(10.6, 9.4))
for i, j in pairs:
    ax.add_patch(plt.Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, color=U.BATCH if sep[i, j] else U.NEUTRAL, lw=0))
ax.set_xlim(-0.5, len(ORDER) - 0.5); ax.set_ylim(len(ORDER) - 0.5, -0.5); ax.set_aspect("equal")
ax.set_yticks(range(len(ORDER)), board.label); ax.set_xticks(range(len(ORDER)), [str(i + 1) for i in range(len(ORDER))])
ax.xaxis.tick_top(); ax.tick_params(length=0); ax.spines["bottom"].set_visible(False)
ax.set_xlabel("Rank of the lower-placed system", labelpad=8); ax.xaxis.set_label_position("top")
ax.set_title(f"{n_tied} of {len(pairs)} pairs are not separated under the strict correction", pad=34)
ax.legend(handles=[Patch(color=U.BATCH, label=f"Separated (paired test, Holm-corrected for {len(pairs)} comparisons)"), Patch(color=U.NEUTRAL, label="Not separated")],
          frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.02))
fig.savefig(FIG / "fig2_pairs.png"); plt.show()
i, j = 0, 1
print(f"top two: {ORDER[0]} beats {ORDER[1]} on {int((S[:, 0] & ~S[:, 1]).sum())} recordings and loses on {int((~S[:, 0] & S[:, 1]).sum())}; unadjusted p = {raw_p[0]:.2f}")
for a_, b_ in [(0, 2), (1, 2)]:
    print(f"   {ORDER[a_]} against {ORDER[b_]}: {int((S[:, a_] & ~S[:, b_]).sum())} to {int((~S[:, a_] & S[:, b_]).sum())}; unadjusted p = {raw_p[pairs.index((a_, b_))]:.2f}")
print(f"pairs with p < 0.05 before any correction: {int((raw_p < 0.05).sum())}; after Holm (controls the chance of even one false claim): {len(pairs) - n_tied}; "
      f"after Benjamini-Hochberg (controls the share of false claims at 5%): {int((bh_p < 0.05).sum())}")
dropped = raw_p[(raw_p < 0.05) & (adj_p >= 0.05)]
print(f"the {len(dropped)} pairs Holm drops have unadjusted p from {dropped.min():.4f} to {dropped.max():.3f}")
C_IDX = [ORDER.index(s_) for s_ in ORDER if s_ in COMPLETE]
disc = np.median([((S[:, i] != S[:, j]).mean()) for i, j in combinations(C_IDX, 2)])
print(f"median share of recordings on which two complete systems disagree: {disc:.3f}")
print("recordings needed for a paired comparison to detect a gap (80% power, 5%): 3 points ->", U.paired_n(disc, 0.03), "| 5 points ->", U.paired_n(disc, 0.05), "| 10 points ->", U.paired_n(disc, 0.10))
dall = [float((S[:, i] != S[:, j]).mean()) for i, j in combinations(C_IDX, 2)]
print(f"that share ranges from {min(dall):.2f} to {max(dall):.2f} across pairs; for the top three pairs it is {[round(float((S[:, a_] != S[:, b_]).mean()), 2) for a_, b_ in [(0, 1), (0, 2), (1, 2)]]}")
rate = S.mean(0)
print(f"under Holm, the smallest gap that is separated is {min(abs(rate[i] - rate[j]) for i, j in pairs if sep[i, j]) * 100:.1f} points and the largest that is not is "
      f"{max(abs(rate[i] - rate[j]) for i, j in pairs if not sep[i, j]) * 100:.1f}; with no correction the smallest significant gap is {min(abs(rate[i] - rate[j]) for (i, j), p in zip(pairs, raw_p) if p < 0.05) * 100:.1f}")
# The same counts for the complete systems only, with each correction applied to that smaller family.
cp = [k for k, (i, j) in enumerate(pairs) if i in C_IDX and j in C_IDX]
print(f"complete systems only: {len(cp)} pairs; p < 0.05 with no correction {int((raw_p[cp] < 0.05).sum())}; Holm {int((U.holm(raw_p[cp]) < 0.05).sum())}; Benjamini-Hochberg {int((U.benjamini_hochberg(raw_p[cp]) < 0.05).sum())}")
print(f"of the {len(pairs) - n_tied} pairs separated in the full table, {sum(bool(sep[i, j]) for i, j in pairs if i not in C_IDX or j not in C_IDX)} are comparisons with the truncated Inworld streaming run")
for lo_, hi_ in [(0, 6), (7, 18)]:
    blk = [k for k, (i, j) in enumerate(pairs) if lo_ <= i and j <= hi_]
    print(f"inside ranks {lo_ + 1} to {hi_ + 1} ({len(blk)} pairs): separated under Holm {int((adj_p[blk] < 0.05).sum())}, under Benjamini-Hochberg {int((bh_p[blk] < 0.05).sum())}"
          + (f" {[(pairs[k][0] + 1, pairs[k][1] + 1) for k in blk if bh_p[k] < 0.05]}" if lo_ == 0 else ""))
rng_t = np.random.default_rng(SEED + 2)
BT = rng_t.integers(0, N, size=(4000, N))
print("paired differences among the top three, with 95% intervals from resampling recordings:")
for a_, b_ in [(0, 1), (0, 2), (1, 2)]:
    dd = S[:, a_].astype(float) - S[:, b_].astype(float)
    print(f"   {ORDER[a_]} minus {ORDER[b_]}: {dd.mean() * 100:+.1f} points ({np.percentile(dd[BT].mean(1), 2.5) * 100:+.1f} to {np.percentile(dd[BT].mean(1), 97.5) * 100:+.1f})")
ties

# %% [markdown]
# **Observations**
#
# - How many gaps hold up depends on the correction and on which systems are counted, so each is stated. Among the 22 systems with complete transcripts there are 231 pairs. Under Holm, which guards against even one false claim, 111 are separated and 120 are not. Under Benjamini-Hochberg, which allows 5% of claims to be false, 152 are separated. With no correction, 155 are. The chart's 133 of 253 adds the 22 comparisons with the truncated Inworld streaming run, all of which are separated.
# - "Not separated" is weaker than "equal". Under Holm the smallest gap that is separated is 10.7 points and the largest that is not is 11.7. With no correction a gap of 6.0 points is already significant. Many of the pairs Holm leaves out are probably real gaps that 300 recordings cannot confirm to that standard.
# - The top three cannot be told apart by any method used here. OpenAI GPT Live Transcribe against Deepgram Nova-3 is 25 recordings to 25 (p = 1.00), a difference of 0.0 points with an interval of minus 4.7 to plus 4.7. Deepgram against ElevenLabs Scribe v2 is 26 to 23 (p = 0.78; plus 1.0, minus 3.7 to plus 5.7). OpenAI against ElevenLabs is 30 to 27 (p = 0.79; plus 1.0, minus 4.0 to plus 6.0). So "tie" here means indistinguishable to within about 5 points, which is not the same as shown to be equal.
# - Below the top three, the answer depends on the correction. Inside ranks 1 to 7, Holm separates no pair, and Benjamini-Hochberg separates 8 of the 21: ranks 1 and 2 from ranks 5, 6 and 7, and rank 3 from ranks 6 and 7. Inside ranks 8 to 19, Holm separates 1 of the 66 pairs and Benjamini-Hochberg 16.
# - On how much data would settle it. A typical pair of systems disagrees on 29% of recordings (the range is 11% to 50%, and 16% to 19% among the top three). At the typical rate, one planned comparison needs about 220 recordings to detect a 10-point gap with 80% power, about 900 for a 5-point gap and about 2,500 for a 3-point gap. So with 300 recordings a single planned comparison can detect a gap of roughly 9 points, and after correcting for every pair nothing under about 11 points is separated.
# - The batch against streaming contrasts in 7.3 are a separate family, fixed by the data, and are tested there on their own. That is why Deepgram's two modes (ranks 2 and 5) are not separated under Holm in this table and are separated in the next section.

# %% [markdown]
# ### 7.3 Batch against streaming
#
# Nine vendors have both a batch and a streaming entry. Because both runs heard the same recordings, the difference can be
# measured recording by recording, and its interval comes from resampling recordings (10,000 draws). The nine contrasts are
# fixed by the data, every vendor that has both modes, so they are tested on their own and are not part of the 253-pair
# correction in 7.2.
#
# The pairs are not equally clean, and the table says so for each: whether the two entries carry the same model name in
# the run metadata, and whether the streaming transcripts are complete.

# %%
BOOT = rng.integers(0, N, size=(10000, N))
PAIRS = [("Deepgram", "deepgram_nova3", "deepgram_nova3_streaming"), ("Google", "google_cloud_chirp_3", "google_cloud_chirp_3_streaming"),
         ("xAI", "xai_grok_voice_transcribe_2_0", "xai_grok_voice_transcribe_2_0_streaming"), ("Meta", "meta_muse_voice_transcribe_1_0", "meta_muse_voice_transcribe_1_0_streaming"),
         ("ElevenLabs", "elevenlabs_scribe_v2", "elevenlabs_scribe_v2_realtime_streaming"), ("AssemblyAI", "assemblyai_universal_3_5_pro", "assemblyai_universal_3_6_pro_streaming"),
         ("Mistral", "mistral_voxtral_mini_transcribe_2", "mistral_voxtral_mini_transcribe_realtime_streaming"), ("OpenAI", "openai_gpt_transcribe", "openai_gpt_live_transcribe_streaming"),
         ("Inworld", "inworld_stt_1", "inworld_stt_1_streaming")]
rows = []
for v, a, b in PAIRS:
    d = success[a].to_numpy(float) - success[b].to_numpy(float)
    lo, hi = np.percentile(d[BOOT].mean(1), [2.5, 97.5])
    bb, cc = int((success[a] & ~success[b]).sum()), int((~success[a] & success[b]).sum())
    rows.append({"vendor": v, "batch": success[a].mean(), "streaming": success[b].mean(), "drop": d.mean(), "low": lo, "high": hi,
                 "batch-only wins": bb, "streaming-only wins": cc, "p": U.mcnemar_exact(bb, cc),
                 "batch rank": ORDER.index(a) + 1, "streaming rank": ORDER.index(b) + 1,
                 "batch model": systems.loc[a, "model"], "streaming model": systems.loc[b, "model"], "same model name": systems.loc[a, "model"] == systems.loc[b, "model"],
                 "streaming settings": json.dumps(raw_preds[b]["run_metadata"].get("inference_settings") or {})[:60],
                 "streaming transcripts complete": b in COMPLETE})
modes = pd.DataFrame(rows).set_index("vendor")
whole = modes["streaming transcripts complete"]
modes.loc[whole, "p, Holm over the complete contrasts"] = U.holm(modes.loc[whole, "p"].to_numpy())
modes.to_csv(OUT / "batch_vs_streaming.csv")

fig, ax = plt.subplots(figsize=(8.6, 5.6))
for y, (v, r) in enumerate(modes.iterrows()):
    ax.plot([r.streaming, r.batch], [y, y], color=U.LINK, lw=2, zorder=1)
    ax.plot(r.batch, y, "o", color=U.BATCH, ms=9, mec=U.SURFACE, mew=1.5, zorder=2); ax.plot(r.streaming, y, "s", color=U.STREAM, ms=9, mec=U.SURFACE, mew=1.5, zorder=2)
    if abs(r["drop"]) < 0.005:
        note = f"no difference  (95% interval: {-r.low * 100:.0f} gained to {r.high * 100:.0f} lost)"
    elif r["drop"] >= 0:
        note = f"{r['drop'] * 100:.0f} points lost  (95% interval {r.low * 100:.0f} to {r.high * 100:.0f})"
    else:
        note = f"{-r['drop'] * 100:.0f} points gained  (95% interval {-r.high * 100:.0f} to {-r.low * 100:.0f})"
    ax.text(0.83, y, note, va="center", ha="left", color=U.INK, fontsize=9.5)
NOTE = {v: (f"{v} (streaming transcripts cut short)" if not r["streaming transcripts complete"] else f"{v} (same model name)" if r["same model name"] else f"{v} (two different models)")
        for v, r in modes.iterrows()}
ax.set_yticks(range(len(modes)), [NOTE[v] for v in modes.index]); ax.invert_yaxis(); ax.set_xlim(0, 0.8); U.pct_axis(ax); U.tidy(ax)
ax.set_xlabel("Recordings with every detail captured correctly"); ax.set_title("Same vendor, same recordings: batch against streaming")
ax.legend(handles=MODE_LEGEND, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=2)
fig.savefig(FIG / "fig3_batch_vs_streaming.png"); plt.show()
modes.round(3)

# %%
# Where does streaming lose? Capture rate by family of detail, batch minus streaming, for the vendors whose streaming run is complete.
four = [p for p in PAIRS if p[2] in COMPLETE]
fam = []
for v, a, b in four:
    ea, eb = ent[ent.system == a].set_index(["rec", "idx"]), ent[ent.system == b].set_index(["rec", "idx"])
    g = pd.DataFrame({"family": ea.family, "batch": ea.correct, "streaming": eb.correct}).groupby("family").mean()
    g["vendor"] = v
    fam.append(g.reset_index())
fam = pd.concat(fam)
fam["drop"] = fam.batch - fam.streaming
fam.pivot(index="family", columns="vendor", values="drop").round(3)

# %% [markdown]
# **Observations**
#
# - These are results for the runs in the published files, which date from May to October 2026. The last bullet but two explains why that matters.
# - There is no general streaming penalty in these files. Of the eight vendors whose streaming transcripts are complete, four are clearly lower in streaming, one is lower by a margin that could be chance, two show no measurable difference, and one is higher. After a Holm correction across the eight contrasts, Deepgram (p = 0.018), Google (0.003), ElevenLabs, AssemblyAI and OpenAI (0.009) remain, and Mistral (0.22) does not.
# - Where the same model name is recorded in both modes, the answer still depends on the vendor. Deepgram loses 7 points (2 to 12) and Google 10 (5 to 15). xAI and Meta show no measurable difference: for both, streaming is 0.3 points ahead, with intervals of about 4 to 5 points either side. The same model name is not proof of the same model or settings; xAI's two entries, for example, record different voice-activity thresholds.
# - The two largest drops are between differently named models. ElevenLabs's streaming entry (Scribe v2 Realtime) is 21 points below its batch one (16 to 27). AssemblyAI's streaming entry is Universal-3.6 Pro and its batch entry Universal-3.5 Pro, and the gap is 24 points (18 to 30). Mistral's realtime model is 4 points below its batch model (0 to 9). For these three the comparison is between two products.
# - OpenAI points the other way. Its streaming model, GPT Live Transcribe, is 8 points ahead of its batch model, GPT Transcribe (3 to 12), and is joint first on the whole board.
# - Inworld's 38-point drop reflects the transcripts that end early (section 3.2) and says nothing about streaming.
# - The size of a vendor's loss is not stable across runs. The public leaderboard is a later run of some of the same systems, and it shows ElevenLabs losing 9 points where these files show 21, and Google 2 where these files show 10 (section 7.8). ElevenLabs's realtime entry is 46.3% in these files and 59.0% on the leaderboard. These figures describe these runs, and should not be read as fixed properties of the vendors.
# - What does hold in both versions is the practical point: a vendor's batch rank does not predict its streaming rank. In these files ElevenLabs is 3rd of 23 in batch and 18th in streaming, and OpenAI's streaming model is joint first.
# - Where streaming loses, it loses in different places. ElevenLabs loses 14 points of capture on web and code strings. AssemblyAI loses 17 points on codes and IDs. Deepgram loses under 4 points in every family. OpenAI's streaming model gains 4 to 5 points on codes and IDs and on web and code strings.
# - Scope. The paper says streaming systems receive audio in chronological chunks and only final transcripts are scored, with provider defaults apart from the settings needed to select the model and language. It covers the first 12 systems. The settings actually recorded for every run are printed in section 7.4, and they are not the same kind of settings for every vendor.

# %% [markdown]
# ### 7.4 How much is the judge doing?
#
# The benchmark is explicit that a spoken rendering counts. For its word-error score the README says: "the scorer accepts
# either the documented acoustic rendering or canonical rendering as the reference. A system that writes `212-555-0100` is
# therefore not penalized relative to one that writes `two one two five five five zero one zero zero`." The judge follows
# the same idea: the paper says it asks whether each written value "is recoverable from the ASR transcript" (section 3.3).
# That is a reasonable rule for a benchmark about hearing. It also means the score says little about formatting that
# someone downstream may still have to do.
#
# The measure from section 5 puts a number on that for each system: of the details whose written form at least one
# system produced (the attainable ones), how many does this system's transcript already contain? Only the 22 complete
# systems are compared.

# %%
ORDER_C = [s_ for s_ in ORDER if s_ in COMPLETE]
att = ent[ent.attainable & ent.system.isin(COMPLETE)]
form = att.groupby("system").agg(judge=("correct", "mean"), written=("written", "mean"), written_same_case=("written_cs", "mean")).loc[ORDER_C]
form["judge minus written"] = form.judge - form.written
form.insert(0, "label", systems.label.loc[ORDER_C])
form.to_csv(OUT / "judge_vs_written.csv")
fig, ax = plt.subplots(figsize=(8.6, 7.8))
for y, s in enumerate(ORDER_C):
    ax.plot([form.written[s], form.judge[s]], [y, y], color=U.LINK, lw=2, zorder=1)
    ax.plot(form.judge[s], y, MK[s], color=COL[s], ms=8, mec=U.SURFACE, mew=1.5, zorder=2)
    ax.plot(form.written[s], y, MK[s], color=U.SURFACE, ms=8, mec=COL[s], mew=2, zorder=2)
ax.set_yticks(range(len(ORDER_C)), form.label); ax.invert_yaxis(); ax.set_xlim(0, 1.0); U.pct_axis(ax); U.tidy(ax)
ax.set_xlabel(f"Share of the {int(attainable.sum()):,} details whose written form at least one system produced (ignoring case)")
ax.set_title("Judged correct against written form already in the transcript")
ax.legend(handles=MODE_LEGEND + [Line2D([], [], marker="o", color=U.INK2, lw=0, ms=8, label="Filled: judged correct"),
                                 Line2D([], [], marker="o", color=U.SURFACE, mec=U.INK2, mew=2, lw=0, ms=8, label="Hollow: written form in the transcript")],
          frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.075), ncol=2, fontsize=9)
fig.savefig(FIG / "fig7_judge_vs_written.png"); plt.show()
by_family = att.groupby("family").agg(details=("idx", lambda x: len(x) // len(COMPLETE)), judge=("correct", "mean"), written=("written", "mean"))
print(by_family.round(3))
rho = form.judge.rank().corr(form.written.rank())
zr = np.arctanh(rho); half = 1.96 / np.sqrt(len(form) - 3)
print(f"\nrank by judged capture against rank by written form, {len(form)} systems: Spearman {rho:.2f} (approximate 95% interval {np.tanh(zr - half):.2f} to {np.tanh(zr + half):.2f})")
rho_b = board.loc[ORDER_C, "task success"].rank().corr(form.written.rank())
zb = np.arctanh(rho_b)
print(f"rank on the board (task success) against rank by written form: Spearman {rho_b:.2f} (approximate 95% interval {np.tanh(zb - half):.2f} to {np.tanh(zb + half):.2f})")
print("\nsettings recorded for each run (from the run metadata):")
for s_ in ORDER_C:
    print(f"   {systems.label[s_]:45s} {json.dumps(raw_preds[s_]['run_metadata'].get('inference_settings') or {})[:150]}")
form.round(3)

# %% [markdown]
# **Observations**
#
# - Systems differ enormously in how often their transcripts already contain the written form. On the 1,241 attainable details, Google Chirp 3 in batch and AssemblyAI Universal-3.5 Pro have it for 72%, and Google Chirp 3 in streaming for 68%. ElevenLabs Scribe v2 in batch has it for 30%. The two systems tied for first place, OpenAI GPT Live Transcribe and Deepgram Nova-3, have it for 16% and 13%.
# - Requiring upper and lower case to match changes most systems by a few points and a few by a lot. Deepgram's transcripts are entirely lower case, so it falls from 13% to 2%. Google Chirp 3 in batch goes from 72% to 64%.
# - Systems higher on the board tend to write the value out less often. The rank correlation between task success and the written-form rate is minus 0.48 (minus 0.75 to minus 0.08). Against judged capture on the same details it is minus 0.30 (minus 0.64 to plus 0.13). The 22 systems include batch and streaming entries from the same vendors, so these intervals are narrower than they should be. The safe statement is that the relationship is not positive.
# - Part of this is the settings, not the models. The settings printed above are what the benchmark recorded for each run, and they differ in kind. Deepgram's batch run records no settings at all, so no formatting option was on. xAI's runs record `format: true`, which the README says enables inverse text normalisation. So this is a comparison of each system as the benchmark configured it, and a vendor with formatting off might score very differently with it on.
# - The benchmark does not hide the underlying rule: the passages quoted above say a spoken rendering is not penalised. What this section adds is the size of the effect, system by system.
# - What it means in practice. For a voice agent where a language model reads the transcript next, the benchmark's score asks the right question. For a pipeline that parses the transcript directly, with a pattern for an email address or an order number, a system near the top of the board may hand over very few ready-to-use values as configured here.
# - The test is strict by construction: one character out of place fails it.

# %% [markdown]
# ### 7.5 Which kinds of detail get lost
#
# Capture rate by kind of detail, pooled over the 22 systems with complete transcripts. Details in the same recording are not
# independent (a bad recording hurts all of them), so the intervals come from resampling whole recordings.

# %%
WORKING = [s for s in ORDER if s != "inworld_stt_1_streaming"]
e_c = ent[ent.system.isin(WORKING)]
clip_ids = success.index.to_numpy()
types = sorted(gold.etype.unique())
H = e_c.groupby(["rec", "etype"]).correct.sum().unstack(fill_value=0).reindex(index=clip_ids, columns=types, fill_value=0).to_numpy(float)
C = e_c.groupby(["rec", "etype"]).correct.size().unstack(fill_value=0).reindex(index=clip_ids, columns=types, fill_value=0).to_numpy(float)
B4 = rng.integers(0, N, size=(4000, N))
bs = H[B4].sum(1) / np.maximum(C[B4].sum(1), 1)
et = pd.DataFrame({"targets": gold.etype.value_counts().reindex(types), "family": [FAMILY[t] for t in types], "rate": H.sum(0) / C.sum(0),
                   "low": np.percentile(bs, 2.5, axis=0), "high": np.percentile(bs, 97.5, axis=0)}, index=types).sort_values("rate")
best = e_c.groupby(["etype", "system"]).correct.mean().unstack()
et["best system"], et["worst system"] = best.max(1), best.min(1)
et.to_csv(OUT / "detail_types.csv")

fig, ax = plt.subplots(figsize=(8.6, 7.4))
for y, (t, r) in enumerate(et.iterrows()):
    ax.plot([r.low, r.high], [y, y], color=U.BATCH, lw=2, solid_capstyle="round"); ax.plot(r.rate, y, "o", color=U.BATCH, ms=8, mec=U.SURFACE, mew=1.5)
nice = lambda t: t.replace("_", " ").capitalize().replace("Url", "URL").replace("Cli ", "CLI ").replace("Ip ", "IP ").replace(" id", " ID")
ax.set_yticks(range(len(et)), [f"{nice(t)}  (n={int(r.targets)})" for t, r in et.iterrows()]); ax.invert_yaxis()
ax.set_xlim(0.3, 1.0); U.pct_axis(ax); U.tidy(ax)
ax.set_xlabel(f"Share captured, pooled over {len(WORKING)} systems, with 95% interval (resampling recordings)")
ax.set_title("What gets lost: capture rate by kind of detail")
fig.savefig(FIG / "fig4_detail_types.png"); plt.show()
et.round(3)

# %%
# Does a spoken word outside the word list go with lower capture? Same resampling, split by the flag from section 5.
flag = e_c.groupby(["rec", "has_unusual_word"]).correct.agg(["sum", "size"]).unstack(fill_value=0).reindex(clip_ids, fill_value=0)
hs, cs = flag["sum"].to_numpy(float), flag["size"].to_numpy(float)
r = hs[B4].sum(1) / cs[B4].sum(1)
diff = r[:, 0] - r[:, 1]
print(f"capture without an out-of-list word: {hs[:, 0].sum() / cs[:, 0].sum():.3f} | with one: {hs[:, 1].sum() / cs[:, 1].sum():.3f} | gap {hs[:, 0].sum() / cs[:, 0].sum() - hs[:, 1].sum() / cs[:, 1].sum():.3f} "
      f"(95% interval {np.percentile(diff, 2.5):.3f} to {np.percentile(diff, 97.5):.3f})")
uw = e_c.groupby(["family", "has_unusual_word"]).correct.agg(["mean", "size"]).unstack()
uw.columns = ["rate, in list", "rate, out of list", "n in list", "n out of list"]
uw[["n in list", "n out of list"]] = (uw[["n in list", "n out of list"]] / len(WORKING)).round().astype("Int64")
display(uw.round(3))
# The flag is concentrated in the hardest kinds, so the pooled gap mostly restates 7.5's first chart. The fair comparison is inside each kind.
k = e_c.groupby(["etype", "has_unusual_word"]).correct.agg(["mean", "size"]).unstack()
k.columns = ["rate, in list", "rate, out of list", "n in list", "n out of list"]
k[["n in list", "n out of list"]] = (k[["n in list", "n out of list"]] / len(WORKING)).round()
k = k.dropna()
k = k[(k["n in list"] >= 5) & (k["n out of list"] >= 5)]
k["gap"] = k["rate, in list"] - k["rate, out of list"]
w = np.minimum(k["n in list"], k["n out of list"])
print(f"kinds with at least 5 details on each side: {len(k)}; gap inside kinds, weighted by the smaller side: {(k.gap * w).sum() / w.sum():.3f}; kinds where the flagged details do worse: {int((k.gap > 0).sum())} of {len(k)}")
k.round(3)

# %%
# A second mechanical flag, suggested by reading the failures in 7.6: a plural word spoken immediately before "slash"
# ("tests slash auth"). The plural s and the s of "slash" run together, so "tests slash" and "test slash" sound alike.
gold["plural_before_slash"] = gold.acoustic.str.lower().str.contains(r"\b[a-z]{3,}s slash\b", regex=True)
paths = e_c[e_c.etype.isin(["file_path", "url", "command"])].merge(gold[["rec", "idx", "plural_before_slash"]], on=["rec", "idx"])
pf = paths.groupby(["rec", "plural_before_slash"]).correct.agg(["sum", "size"]).unstack(fill_value=0).reindex(clip_ids, fill_value=0)
ph, pc = pf["sum"].to_numpy(float), pf["size"].to_numpy(float)
pr = ph[B4].sum(1) / pc[B4].sum(1)
pd_ = pr[:, 0] - pr[:, 1]
n_flag = int(gold[gold.etype.isin(["file_path", "url", "command"])].plural_before_slash.sum())
print(f"file paths, URLs and commands: {int(gold.etype.isin(['file_path', 'url', 'command']).sum())}; with a plural before 'slash': {n_flag}")
print(f"capture without it: {ph[:, 0].sum() / pc[:, 0].sum():.3f} | with it: {ph[:, 1].sum() / pc[:, 1].sum():.3f} | gap {ph[:, 0].sum() / pc[:, 0].sum() - ph[:, 1].sum() / pc[:, 1].sum():.3f} "
      f"(95% interval {np.percentile(pd_, 2.5):.3f} to {np.percentile(pd_, 97.5):.3f})")
paths.groupby(["etype", "plural_before_slash"]).correct.agg(["mean", "size"]).assign(size=lambda x: (x["size"] / len(WORKING)).round().astype(int)).unstack().round(3)

# %% [markdown]
# **Observations**
#
# - There are three tiers. URLs (43%), commands (50%), file paths (54%), postal addresses (57%) and email addresses (63%) are close to a coin flip. Command-line flags, environment variables, code symbols and IP addresses sit at 80% to 88%. Everything else, from product codes to percentages, is at 88% to 99%.
# - Systems differ most on the hard kinds. For commands the best system captures 78% and the weakest 8%. For file paths it is 71% and 8%.
# - The out-of-list flag looks dramatic when pooled (58% capture against 90%) and that figure should not be used. The flag marks every URL and most commands and addresses, so the pooled gap mostly restates the first point. Inside the 8 kinds that have at least five details on each side, the gap is about 2 points, flagged details do worse in 6 of the 8, and file paths go the other way. The model in 7.7, which accounts for kind, detail, recording and subject domain, puts the odds of capture for a flagged detail at 0.55 times those of an unflagged one (0.37 to 0.83). So there is an association, and it is modest.
# - A plural spoken just before "slash" goes with lower capture among file paths, URLs and commands: 41% against 57%, a gap of 17 points (8 to 25), and in the same direction in all three kinds. This pattern was noticed while reading the failures in 7.6 and then tested on the same recordings, so it needs confirming on new data before it is relied on.

# %% [markdown]
# ### 7.6 The recordings nobody gets right
#
# If some recordings defeat every system, the benchmark has a ceiling below 100%, and the reason matters: a detail that is
# hard to hear is a fair test, while a detail that cannot be known from the audio is not.

# %%
per_clip = success.mean(1)
dead = per_clip[per_clip == 0].index
any_right = int((success.any(axis=1)).sum())
print(f"recordings no system gets fully right: {len(dead)} of {N}; at least one system right: {any_right} ({any_right / N:.1%}), which is the best score any choice of system per recording could reach")
print(f"recordings every one of the {len(WORKING)} complete systems gets right: {int(success[WORKING].all(axis=1).sum())}")
miss_all = ent.groupby(["rec", "idx"]).correct.sum()
universal = gold.set_index(["rec", "idx"]).loc[miss_all[miss_all == 0].index].reset_index()
print(f"details missed by all {NSYS} systems: {len(universal)} of {len(gold)}, spread over {universal.rec.nunique()} of the {len(dead)} dead recordings")
print("by kind:", universal.etype.value_counts().to_dict())
print(f"contain an out-of-list spoken word: {int(universal.has_unusual_word.sum())} of {len(universal)} (against {gold.has_unusual_word.mean():.1%} of all details)")
ev = ent[ent.system.isin(["deepgram_nova3", "elevenlabs_scribe_v2", "openai_gpt_live_transcribe_streaming"])].pivot_table(index=["rec", "idx"], columns="system", values="evidence", aggfunc="first")
universal = universal.join(ev, on=["rec", "idx"])
universal.to_csv(OUT / "universal_misses.csv", index=False)
universal[["etype", "canonical", "acoustic", "deepgram_nova3", "elevenlabs_scribe_v2", "openai_gpt_live_transcribe_streaming"]]

# %% [markdown]
# Set next to what three of the stronger systems wrote, those 35 fall into six groups. This labelling is a manual judgement
# made for this notebook, from the transcripts alone and without listening to the audio. Each label is keyed to the start of
# the written form so the assignment can be checked line by line.

# %%
P, I, H, W, T, M = ("Plural s lost before 'slash'", "Unfamiliar name said as a word", "Sounds identical to something else", "Real word or place misheard",
                    "Developer tool name", "All systems agree on a different reading")
LABELS = [("tara.voss@besimple", I), ("support+routing@code-lab", M), ("2238 Grayfen", I), ("2411 Harborwyn", I), ("3103 Larkspur", W), ("lane.parker+care@", I),
          ("4141 Rillhaven", I), ("4314 Solace", W), ("fraud-ops.queue@", I), ("kei-rowe@lumenpost", I), ("returns/RMA-2910", P), ("payroll/exports", P),
          ('grep -R "CLM-42A"', P), ("941X-OR-2026", H), ("receipts/travel", P), ("statements/audit/cash_recon", W), ("receipts/refunds", P), ("APP-OR-55Q1", H),
          ("https://stock.cedarcart", P), ("6390 Grayfen", I), ("6563 Harborwyn", I), ("https://inventory.cargoplaza", H), ("https://subscriptions.tradelane", I),
          ("https://admin.partscrate", I), ("https://health.partscrate", I), ("pnpm vitest run src/billing/ledger.test.ts", T), ("tests/auth/login", P),
          ("pytest tests/claims", P), ("test/clinic/referral", W), ("https://health.polargate", P), ("203.0.113.24", M), ("migrations/2026", P),
          ("tests/claims/denial", P), ("iptables -A INPUT", T), ("https://admin.signalpost", I), ("python scripts/check_release.py --strict", P),
          ("tests/billing/refund-ledger", P), ("jules-cade@orbitqueue", I), ("https://status.fixledger", P)]


def label_of(canonical):
    hits_ = [lab for prefix, lab in LABELS if canonical.startswith(prefix)]
    return hits_[0] if hits_ else None


universal["why"] = universal.canonical.map(label_of)
assert universal.why.notna().all(), universal[universal.why.isna()].canonical.tolist()
why = universal.why.value_counts().rename("details").to_frame()
why["example (written form -> what was heard)"] = [
    {P: "tests/auth/login.spec.ts -> test/auth/login.spec.ts", I: "Rillhaven Way -> Roe Haven Way, Rollhaven Way", H: "APP-OR-55Q1 -> APP-0R-55Q1 (letter O or zero); SEA-25 -> C-25",
     W: "Tucson -> Tuscan or Tuscon; clinic -> cleaning", T: "iptables -> in table", M: "code-lab.example.net -> every system wrote a dash where the script has a dot"}[k] for k in why.index]
universal.to_csv(OUT / "universal_misses.csv", index=False)
display(why)
# Two of the examples, counted across all systems so that the wording below can be exact.
for rec_id in sorted(r_ for r_ in universal.rec.unique() if any("Tucson" in c for c in universal[universal.rec == r_].canonical)):
    spell = collections.Counter("Tuscan" if "tuscan" in t else "Tucson" if "tucson" in t else "something else"
                                for t in (U.norm_basic(transcripts.transcript[(s_, rec_id)]) for s_ in raw_preds))
    print(rec_id, f"how {NSYS} systems wrote Tucson:", dict(spell))
plural_items = universal[universal.why == P]
sing = []
for _, r_ in plural_items.iterrows():
    stems = [w_[:-1] for w_ in re.findall(r"\b([a-z]{3,}s) slash\b", r_.acoustic.lower())]
    sing.append(sum(any(re.search(rf"\b{st}\s*(/|slash)", U.norm_basic(transcripts.transcript[(s_, r_.rec)])) for st in stems) for s_ in COMPLETE))
print(f"for the {len(plural_items)} plural items, complete systems (of {len(COMPLETE)}) that wrote the singular before the slash: min {min(sing)}, median {int(np.median(sing))}, max {max(sing)}")
besimple = gold[gold.canonical.str.contains("besimple", case=False)]
print(f"details containing 'besimple' (the benchmark's co-author company): {len(besimple)}; capture over {len(WORKING)} systems {e_c.merge(besimple[['rec', 'idx']], on=['rec', 'idx']).correct.mean():.2f}")
with_name = e_c.merge(gold.assign(has_name=gold.canonical.str.contains("besimple", case=False))[["rec", "idx", "has_name"]], on=["rec", "idx"])
print("   the same comparison inside each kind (capture rate, and number of details):")
print(with_name[with_name.etype.isin(besimple.etype.unique())].groupby(["etype", "has_name"]).correct.agg(rate="mean", details=lambda x: len(x) // len(WORKING)).round(2).to_string())

# %% [markdown]
# **Observations**
#
# - 41 of the 300 recordings (14%) are fully right for none of the 23 systems. Choosing the best of these systems separately for every recording, after the fact, would reach 86.3%. At the other end, only 5 recordings are fully right for all 22 complete systems.
# - 35 details are missed by every system, and they sit in 34 of those 41 recordings. The other 7 have no single shared miss; different systems fail on different details.
# - By the manual reading above, 14 of the 35 look acoustically ambiguous: 11 plurals before "slash", where 18 to 22 of the 22 complete systems wrote the singular, and 3 sound-alikes (the letter O against zero, "sea" against C).
# - 14 are unfamiliar names said as whole words. Some are coined for the benchmark (Grayfen, Harborwyn, partscrate). One is `besimple`, the co-author company's own name. The 14 details that contain it are captured 31% of the time. Inside one kind the comparison is fairer: email addresses with the name are captured 39% of the time against 67% without, and URLs 21% against 45%, on 8 and 6 details. Systems rendered these names in many different ways, so they are better described as hard to spell from sound than as ambiguous.
# - Four are real words that most systems got wrong, and Tucson is one. A second Tucson address is among the 35 and is counted under unfamiliar names, because its street name is coined too. "Tuscan" was written by 9 of the 23 systems in one and by 12 in the other, and the systems that did write Tucson failed on another part of the address.
# - One is a developer tool name (iptables, heard as "in table"). In two more, every system agrees on a reading that differs from the script, which raises the possibility that the recording does not match the script. Without the audio that stays a possibility.
# - For this set of systems these items act as a ceiling, and because every system misses them they do not help separate one system from another. One option for a future version is to spell unfamiliar names letter by letter, as the benchmark already does for the name part of email addresses, or to report them as their own group.

# %% [markdown]
# ### 7.7 Speakers and accents
#
# The README sets a limit that applies to this whole section: the dataset "is not intended as a training corpus, hidden
# leaderboard, universal ASR-quality measure, speaker identification resource, biometric dataset, or demographic profiling
# dataset." What follows is therefore a description of how the results in these files vary with the accent labels the
# authors recorded. It is a lead for a designed study, and it is not a finding about any group of speakers.
#
# Recordings from the same speaker are not independent, and most accent labels have a handful of speakers. Several methods
# are used, and they should agree before anything is said.
#
# **Resampling speakers.** Task success for each recording is averaged over the 22 complete systems. Speakers are then
# resampled with replacement (4,000 draws), which respects the fact that a speaker's recordings rise and fall together.

# %%
clip_tsr = success[WORKING].mean(1).rename("tsr")
cl = clips.join(clip_tsr)
GROUPS = ["US general", "US regional", "British/Canadian", "Other accents", "Labelled neutral"]
spk = sorted(cl.speaker.unique())
SS = cl.groupby(["speaker", "accent_group"]).tsr.sum().unstack(fill_value=0).reindex(index=spk, columns=GROUPS, fill_value=0).to_numpy()
SC = cl.groupby(["speaker", "accent_group"]).tsr.size().unstack(fill_value=0).reindex(index=spk, columns=GROUPS, fill_value=0).to_numpy()
BS = rng.integers(0, len(spk), size=(4000, len(spk)))
with np.errstate(invalid="ignore", divide="ignore"):
    gb = SS[BS].sum(1) / SC[BS].sum(1)
point = SS.sum(0) / SC.sum(0)
acc = pd.DataFrame({"speakers": (SC > 0).sum(0), "recordings": SC.sum(0), "task success": point, "low": np.nanpercentile(gb, 2.5, axis=0), "high": np.nanpercentile(gb, 97.5, axis=0),
                    "gap vs US general": point - point[0], "gap low": np.nanpercentile(gb - gb[:, [0]], 2.5, axis=0), "gap high": np.nanpercentile(gb - gb[:, [0]], 97.5, axis=0)}, index=GROUPS)
mix = cl.groupby("accent_group").agg(details=("n_details", "mean"), dense_or_stress=("difficulty", lambda x: x.isin(["dense", "stress"]).mean()), snr_db=("snr_db", "mean"), words_per_min=("words_per_min", "mean")).reindex(GROUPS)
acc = acc.join(mix)
acc.to_csv(OUT / "accent_groups.csv")

shown = acc.drop(index="Labelled neutral")
fig, ax = plt.subplots(figsize=(8.6, 3.2))
for y, (g, r) in enumerate(shown.iterrows()):
    ax.plot([r.low, r.high], [y, y], color=U.BATCH, lw=2, solid_capstyle="round"); ax.plot(r["task success"], y, "o", color=U.BATCH, ms=8, mec=U.SURFACE, mew=1.5)
ax.set_yticks(range(len(shown)), [f"{g}  ({int(r.speakers)} speakers, {int(r.recordings)} recordings)" for g, r in shown.iterrows()]); ax.invert_yaxis()
ax.set_xlim(0, 1.0); U.pct_axis(ax); U.tidy(ax)
ax.set_xlabel(f"Task success averaged over {len(WORKING)} systems, with 95% interval (resampling speakers)")
ax.set_title("Task success by accent label (10 speakers in the last group)")
fig.savefig(FIG / "fig5_accents.png"); plt.show()
print(cl.groupby("accent").agg(speakers=("speaker", "nunique"), recordings=("tsr", "size"), task_success=("tsr", "mean")).sort_values("recordings", ascending=False).round(3))
per_sys = pd.DataFrame({s: clips.join(success[s].rename("ok")).groupby("accent_group").ok.mean() for s in WORKING}).T
gap_by_system = (per_sys["US general"] - per_sys["Other accents"]).rename("gap")
# Three checks on the gap between "Other accents" and "US general".
sm = cl.groupby("speaker").agg(tsr=("tsr", "mean"), group=("accent_group", "first"))
a_, b_ = sm[sm.group == "US general"].tsr.to_numpy(), sm[sm.group == "Other accents"].tsr.to_numpy()
from scipy import stats
d_ = a_.mean() - b_.mean()
se_ = np.sqrt(a_.var(ddof=1) / len(a_) + b_.var(ddof=1) / len(b_))
df_ = se_ ** 4 / ((a_.var(ddof=1) / len(a_)) ** 2 / (len(a_) - 1) + (b_.var(ddof=1) / len(b_)) ** 2 / (len(b_) - 1))
tcrit = stats.t.ppf(0.975, df_)
pool = np.concatenate([a_, b_])
perm = np.array([(lambda z: z[:len(a_)].mean() - z[len(a_):].mean())(rng_x.permutation(pool)) for _ in range(20000)])
print(f"1. on speaker averages (53 against 10 speakers): gap {d_:.3f}, Welch 95% interval {d_ - tcrit * se_:.3f} to {d_ + tcrit * se_:.3f}; permutation p = {(np.abs(perm) >= abs(d_)).mean():.4f}")
loo = [cl[cl.accent_group == "US general"].tsr.mean() - cl[(cl.accent_group == "Other accents") & (cl.speaker != sp)].tsr.mean() for sp in cl[cl.accent_group == "Other accents"].speaker.unique()]
print(f"2. leaving out one of the 10 speakers at a time: gap from {min(loo):.3f} to {max(loo):.3f}")
two = cl[cl.accent_group.isin(["US general", "Other accents"])]
cell = two.groupby(["domain", "difficulty", "accent_group"]).tsr.agg(["mean", "size"]).unstack()
cell = cell.dropna()
wts = cell[("size", "Other accents")]
std_gap = ((cell[("mean", "US general")] - cell[("mean", "Other accents")]) * wts).sum() / wts.sum()
print(f"3. comparing only within the same domain and difficulty (weights: the Other-accent recordings, {int(wts.sum())} of {int((two.accent_group == 'Other accents').sum())} have a match): gap {std_gap:.3f}")
print("   share of each group's recordings by domain:"); print(pd.crosstab(two.accent_group, two.domain, normalize="index").round(2).to_string())
print(f"\nthe gap, system by system: smallest {gap_by_system.min():.3f} ({systems.label[gap_by_system.idxmin()]}), largest {gap_by_system.max():.3f} ({systems.label[gap_by_system.idxmax()]}); positive for {int((gap_by_system > 0).sum())} of {len(WORKING)} systems")
acc.round(3)

# %% [markdown]
# **A mixed-effects model.** The last method models every verdict from the 22 complete systems at once (32,604 of them).
# System, difficulty, subject domain, accent group, audio quality, speaking rate and the out-of-list-word flag are fixed effects. Four things
# get a random effect: the individual detail, the recording, the speaker and the kind of detail. The detail-level effect
# matters most: each detail is judged 22 times, and without it those 22 verdicts would be counted as independent evidence.
# The model is fitted with `glmer` from R's lme4, and any convergence warning is printed.

# %%
long = ent.loc[ent.system.isin(COMPLETE), ["system", "vendor", "mode", "rec", "idx", "speaker", "etype", "family", "difficulty", "domain", "accent_group", "has_unusual_word", "correct"]].copy()
long = long.join(clips[["snr_db_z", "words_per_min_z"]], on="rec")
long["correct"] = long.correct.astype(int); long["has_unusual_word"] = long.has_unusual_word.astype(int)
long.to_csv(OUT / "long.csv", index=False)
run = subprocess.run(["Rscript", "glmm.R"], capture_output=True, text=True)
print(run.stdout[-3000:]); print(run.stderr[-1500:])

# %%
fx = pd.read_csv(OUT / "glmm_fixed.csv")
fx["odds ratio"] = np.exp(fx.estimate); fx["or low"] = np.exp(fx.estimate - 1.96 * fx.se); fx["or high"] = np.exp(fx.estimate + 1.96 * fx.se)
display(fx[~fx.term.str.startswith("system")].round(3))
rnd = pd.read_csv(OUT / "glmm_random.csv")
sys_eff = np.append(fx[fx.term.str.startswith("system")].estimate.to_numpy(), 0.0)
print("spread left over after the fixed effects (standard deviations, log-odds):")
print(rnd.round(3).to_string(index=False))
print(f"for comparison, the standard deviation of the {len(COMPLETE)} system effects: {sys_eff.std(ddof=1):.3f}")
print("\nlikelihood-ratio tests:\n" + (OUT / "glmm_lrt.txt").read_text())

# %% [markdown]
# **Observations**
#
# - General American (56.4%, 53 speakers), regional American (55.9%) and British or Canadian labels (55.7%) are within a point of each other.
# - Recordings with other accent labels (Nigerian, Indian, Kenyan, Mexican Spanish, Russian, Eastern European; 10 speakers, 31 recordings) reach 33.1%, a raw gap of 23 points.
# - How sure that is depends on the method, and with 10 speakers the wider answer is the safer one. Resampling speakers gives 11 to 36 points. Working from one average per speaker gives 21 points with an interval of 4 to 39. A permutation test on speakers gives p = 0.012, and dropping any one of the 10 speakers leaves the gap between 20 and 26. The direction is consistent; the size is not well pinned down.
# - Part of the raw gap is what those speakers were asked to read. 29% of their recordings are in the technical domain, the hardest one, against 17% for general American. Comparing only within the same domain and difficulty, the gap is 19 points. Detail count and audio quality do not explain it: those recordings have slightly fewer details (4.7 against 5.0) and cleaner audio.
# - The gap appears in 21 of the 22 systems taken alone, by up to 43 points. The exception is AssemblyAI's streaming entry, where it reverses (11 points the other way).
# - The model points the same way. With system, difficulty, subject domain, audio quality, speaking rate and the out-of-list flag held constant, and effects for detail, recording, speaker and kind, the odds of capturing a detail are 0.35 times those for general American (0.21 to 0.57). Dropping the accent groups together makes the model fit worse (p = 0.0005, a test of all four groups at once). The model converged without warnings and the fit is not singular. It should not be read as stronger evidence than the checks above: it rests on 10 speakers and on large-sample errors, and because every script is different it cannot separate an accent from what that speaker happened to read. Of the answers here, the range from speaker averages, 4 to 39 points, is the one to quote.
# - The limits are real. This is 10 speakers, and one speaker in the data carries two labels. The grouping is forced by small numbers and says nothing about any single accent: the largest, Nigerian, is 4 speakers and 16 recordings. Speakers did not read the same scripts. The "Labelled neutral" row is 2 speakers. The dataset's own README says it is not a demographic profiling dataset, and its paper says that "Expanded speaker coverage would allow more robust analysis by accent, region, device, and recording condition". This section is an argument for that expanded coverage.
# - On what varies most: after the fixed effects, the spread across kinds of detail (1.64) and across individual details (1.46) is larger than the spread of the 22 system effects (0.65), with speakers (0.51) and recordings (0.20) smaller. These are not strictly like for like, since each is what remains after the other terms. The rough reading is that what is being asked varies more than which system is listening.
# - Audio quality shows no effect, as expected when all of it is clean. The speaking-rate effect is not distinguishable from zero.

# %% [markdown]
# ### 7.8 The public leaderboard against the published verdicts
#
# Section 3.2 found that the public leaderboard shows the August summary table, and that this table does not match the
# per-recording verdicts published alongside it. Here is the size of the disagreement for the 16 systems that have both, and
# what it does to the ranking and to the streaming comparison. Both sides carry the August release's system names. Whether
# they come from the same transcripts is the second question below.

# %%
both = recon.dropna(subset=["summary table"]).set_index("system")
both["rank from files"] = both["from files"].rank(ascending=False, method="min").astype(int)
both["rank in table"] = both["summary table"].rank(ascending=False, method="min").astype(int)
both["label"] = pd.Series(gh_label)
fig, ax = plt.subplots(figsize=(8.6, 5.8))
for y, (s, r) in enumerate(both.iterrows()):
    ax.plot([r["from files"], r["summary table"]], [y, y], color=U.LINK, lw=2, zorder=1)
    ax.plot(r["from files"], y, "o", color=U.INK2, ms=8, mec=U.SURFACE, mew=1.5, zorder=2); ax.plot(r["summary table"], y, "D", color=U.BATCH, ms=7, mec=U.SURFACE, mew=1.5, zorder=2)
ax.set_yticks(range(len(both)), both.label); ax.invert_yaxis(); ax.set_xlim(0, 0.8); U.pct_axis(ax); U.tidy(ax)
ax.set_xlabel("Task success"); ax.set_title("The public leaderboard against the published verdicts")
ax.legend(handles=[Line2D([], [], marker="o", color=U.INK2, lw=0, ms=8, label="Recomputed from the published per-recording verdicts (judge: gpt-5.5)"),
                   Line2D([], [], marker="D", color=U.BATCH, lw=0, ms=7, label="Public leaderboard (a separate run; its page reports judge gpt-5.6-sol)")], frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.1))
fig.savefig(FIG / "fig6_table_vs_files.png"); plt.show()
d = both["table minus files"]
print(f"mean absolute difference {d.abs().mean() * 100:.1f} points; largest {d.abs().max() * 100:.1f} ({both.label[d.abs().idxmax()]}); systems that change rank among these {len(both)}: {int((both['rank from files'] != both['rank in table']).sum())}")
ctem_table = {r["Model"]: float(r["CTEM"]) for r in csv.DictReader(io.StringIO((GH / "baselines" / "results.csv").read_text()))}
ctem_files = {s_: d_["aggregate"]["entity_capture_rate"] for s_, d_ in gh_preds.items()}
dc = pd.Series({s_: ctem_table[s_] - ctem_files[s_] for s_ in both.index})
print(f"the capture-rate column differs too: mean absolute difference {dc.abs().mean() * 100:.1f} points, largest {dc.abs().max() * 100:.1f}")
print(f"typical sampling margin from 7.1: {board['half-width'].median() * 100:.1f} points")
print("direction of the difference: leaderboard higher for", int((d > 0.0011).sum()), "systems, lower for", int((d < -0.0011).sum()))
print("\nwhat streaming costs the same vendor, in the published verdicts and on the leaderboard (points of task success):")
for v_, a_id, b_id, a_tab in [("Deepgram", "deepgram_nova3", "deepgram_nova3_streaming", None), ("Google", "google_cloud_chirp_3", "google_cloud_chirp_3_streaming", None),
                              ("ElevenLabs", "elevenlabs_scribe_v2", "elevenlabs_scribe_v2_realtime_streaming", None)]:
    f_drop = gh_preds[a_id]["aggregate"]["task_success_rate"] - gh_preds[b_id]["aggregate"]["task_success_rate"]
    t_drop = table[a_tab or a_id] - table[b_id]
    print(f"   {v_:11s} verdicts {f_drop * 100:5.1f}   leaderboard {t_drop * 100:5.1f}")
both[["label", "from files", "summary table", "table minus files", "rank from files", "rank in table"]].round(3)

# %% [markdown]
# **Is the judge the whole difference?** There is a way to test it with published numbers. Word error rate is computed from
# the transcript alone and never involves the judge. If the leaderboard had used the published transcripts, its word error
# rate column would equal the one computed from them, whatever judge it used.

# %%
def read_scores(path):
    return {r["Model"]: {k: float(r[k]) for k in ("TSR", "CTEM", "WER")} for r in csv.DictReader(io.StringIO(path.read_text()))}


board_scores = read_scores(GH / "baselines" / "results.csv")
# Both of these tables are computed from published transcripts: the October table, and the frozen paper table for systems since retired.
published_scores = {**read_scores(HF / "baselines" / "paper_results.csv"), **read_scores(HF / "baselines" / "results.csv")}
in_both = [s_ for s_ in board_scores if s_ in published_scores and s_ in gh_preds]
assert all(abs(published_scores[s_]["TSR"] - gh_preds[s_]["aggregate"]["task_success_rate"]) < 1e-9 for s_ in in_both), "a published table disagrees with its own files"
wer_check = pd.DataFrame({"label": pd.Series(gh_label),
                          "WER, published transcripts": pd.Series({s_: published_scores[s_]["WER"] for s_ in in_both}),
                          "WER, leaderboard": pd.Series({s_: board_scores[s_]["WER"] for s_ in in_both}),
                          "task success, published verdicts": pd.Series({s_: published_scores[s_]["TSR"] for s_ in in_both}),
                          "task success, leaderboard": pd.Series({s_: board_scores[s_]["TSR"] for s_ in in_both})}).loc[in_both]
wer_check["WER change"] = wer_check["WER, leaderboard"] - wer_check["WER, published transcripts"]
wer_check["task success change"] = wer_check["task success, leaderboard"] - wer_check["task success, published verdicts"]
wer_check = wer_check.loc[wer_check["WER change"].abs().sort_values().index]
wer_check.to_csv(OUT / "leaderboard_wer_check.csv")
same_t, new_t = wer_check[wer_check["WER change"].abs() < 0.001], wer_check[wer_check["WER change"].abs() >= 0.005]
print(f"systems that can be compared: {len(wer_check)}; with exactly the same word error rate (to 4 decimals): {int((wer_check['WER change'].abs() < 0.00005).sum())}")
print(f"word error rate within 0.1 point: {len(same_t)} systems; their task success differs by {same_t['task success change'].abs().mean() * 100:.1f} points on average and {same_t['task success change'].abs().max() * 100:.1f} at most")
print(f"word error rate different by 0.5 point or more: {len(new_t)} systems; their task success differs by {new_t['task success change'].abs().mean() * 100:.1f} points on average and {new_t['task success change'].abs().max() * 100:.1f} at most")
a35 = "assemblyai_universal_3_5_pro"
print(f"\nAssemblyAI batch row on the leaderboard ({a35}): task success {board_scores[a35]['TSR']:.4f}, capture {board_scores[a35]['CTEM']:.4f}, WER {board_scores[a35]['WER']:.4f}")
print(f"   August file, Universal-3 Pro:    task success {published_scores['assemblyai_universal_3_pro']['TSR']:.4f}, capture {published_scores['assemblyai_universal_3_pro']['CTEM']:.4f}, WER {published_scores['assemblyai_universal_3_pro']['WER']:.4f}")
print(f"   October file, Universal-3.5 Pro: task success {read_scores(HF / 'baselines' / 'results.csv')[a35]['TSR']:.4f}, capture {read_scores(HF / 'baselines' / 'results.csv')[a35]['CTEM']:.4f}, WER {read_scores(HF / 'baselines' / 'results.csv')[a35]['WER']:.4f}")
(wer_check.drop(columns="label").set_index(wer_check.label) * 100).round(2)

# %% [markdown]
# **Observations**
#
# - The leaderboard and the published verdicts differ by 3.6 points of task success on average and by 12.7 at most (ElevenLabs Scribe v2 Realtime: 46.3% from the verdicts, 59.0% on the leaderboard). Among the 16 systems, nine change rank, and that one moves from 10th to 4th. The leaderboard is higher for 10 systems and lower for 6, so this is not a uniform shift. The capture-rate column differs as well, by 1.6 points on average.
# - The disagreement is of the same order as the sampling margin (5.6 points), and for one system it is more than twice that.
# - The judge is not the whole difference. Word error rate involves no judge, yet only 1 of the 15 systems that can be compared has the same word error rate on the leaderboard as in the published transcripts. So the leaderboard is a separate run, with its own transcripts.
# - For 5 systems the word error rate is within 0.1 point, which suggests nearly the same transcripts. For those, task success differs by 1.6 points on average and 2.3 at most. That is the most the change of judge could plausibly account for on this evidence, and it is inside the sampling margin.
# - For 6 systems the word error rate differs by half a point or more, and these include the largest task-success differences: 4.9 points on average and 12.7 at most. The two biggest, ElevenLabs Scribe v2 Realtime (plus 12.7) and AssemblyAI's streaming entry (minus 8.3), are both in this group. They look like new transcripts, not a new judge.
# - This is an inference from summary columns. The leaderboard's transcripts and verdicts are not published, so it cannot be checked directly, and a change in how word error rate was scored cannot be ruled out for the smallest differences.
# - It changes the streaming comparison too. From the published verdicts, ElevenLabs loses 21 points in streaming and Google 10. On the leaderboard the same two lose 9 and 2. Deepgram goes the other way: 7 from the verdicts, 10 on the leaderboard.
# - The AssemblyAI batch row is a different model, not a relabelled one. Its task success equals the August file for Universal-3 Pro, but its capture rate (86.2%) and word error rate (3.9%) are close to the October file for Universal-3.5 Pro (86.5% and 3.8%) and not to Universal-3 Pro (84.5% and 4.3%).
# - The mismatch itself is already reported in two open issues on the repository (section 3.2). What this section adds is the word-error-rate check and the effect on the streaming comparison. The request to Openbenchmarks is the same as theirs: publish the transcripts and verdicts behind the leaderboard.

# %% [markdown]
# ### 7.9 How sure is the judge?
#
# The authors had a person re-check 200 verdicts. A clean audit is good news, and it still leaves room for error: seeing
# zero mistakes in 200 does not prove the rate is zero.

# %%
audit = pd.read_csv(HF / "audit" / "verifier_audit_samples.csv")
agree_n = int((audit.verifier_present.astype(str).str.upper() == audit.human_present.astype(str).str.upper()).sum())
print(f"audited verdicts: {len(audit)}; person agreed with the judge on {agree_n}")
vp = audit.verifier_present.astype(str).str.upper()
n_acc, n_rej = int((vp == "TRUE").sum()), int((vp == "FALSE").sum())
print(f"the audit sample is balanced by verdict ({n_acc} accepted, {n_rej} rejected) and by kind (per kind: {audit.entity_type.value_counts().min()} to {audit.entity_type.value_counts().max()}),")
audited_systems = sorted(audit.model_id.unique())
print(f"while the audited systems' real verdicts are {ent[ent.system.isin(audited_systems)].correct.mean():.0%} accepted; so the bound is computed for each verdict separately")
up_acc, up_rej = 1 - 0.05 ** (1 / n_acc), 1 - 0.05 ** (1 / n_rej)
print(f"95% upper bound on wrongly accepted details: {up_acc:.1%} (0 of {n_acc}); on wrongly rejected details: {up_rej:.1%} (0 of {n_rej})")
print(f"the same limits two-sided (97.5%): {1 - 0.025 ** (1 / n_acc):.1%} and {1 - 0.025 ** (1 / n_rej):.1%}")
k_det = clips.n_details.mean()
print(f"what the first bound allows per recording: with {k_det:.1f} details each, up to {1 - (1 - up_acc) ** k_det:.0%} of the recordings counted as fully right could contain a wrongly accepted detail")
print("systems in the audit:", audit.model_id.nunique(), "| of the", NSYS, "systems analysed here, covered:", len(set(audited_systems) & set(raw_preds)), "| not covered:", sorted(set(raw_preds) - set(audited_systems)))
print("audited systems no longer in the release:", sorted(set(audited_systems) - set(raw_preds)))
print("human_notes values:", audit.human_notes.value_counts().to_dict())

# %% [markdown]
# The mechanical score from section 5 gives a second, much larger check, in one direction only: whenever the exact written
# form is literally in the transcript, did the judge accept it?

# %%
there = ent[ent.written & ent.system.isin(COMPLETE)]
rejected = there[~there.correct]
print(f"verdicts ({len(COMPLETE)} complete systems) where the written form is in the transcript: {len(there):,}; judge accepted {int(there.correct.sum()):,} and rejected {len(rejected)} ({len(rejected) / len(there):.2%})")
print("rejected, by kind:", rejected.etype.value_counts().head(8).to_dict())
rejected.sample(min(12, len(rejected)), random_state=SEED)[["system", "etype", "canonical", "evidence"]]

# %% [markdown]
# **Observations**
#
# - The audit is clean: a person agreed with all 200 verdicts.
# - The sample is balanced by design, about half accepted and half rejected and 7 or 8 per kind, while real verdicts are 87% accepted. So the bound is computed for each verdict type. With 95% confidence, and for the mix of kinds and systems that was audited, at most 3.0% of accepted details are wrong and at most 2.9% of rejected ones (3.7% and 3.5% as two-sided limits). A single pooled figure of 1.5% would understate it.
# - A bound of 3% per detail is loose at the level the leaderboard works at. With 4.9 details per recording it allows up to 14% of the recordings counted as fully right to contain a wrongly accepted detail.
# - The audit was drawn from the 12 systems in the authors' paper and covers the gpt-5.5 judge only. Eight of those systems are among the 23 analysed here, four are no longer in the release, and none of the 15 systems added since July is covered. Every note in the file reads "agree", and the file does not say whether the checker saw the judge's verdict first.
# - The mechanical cross-check is weak support, and it points the same way. When the written form is in the transcript, the judge rejects it in 7 of 12,292 cases (0.06%). In all seven the judge is being stricter than the matching rule: a difference in upper and lower case (`-f` against `-F`, `-R` against `-r`), a missing space (`node-17--dry-run`), or a stray currency sign.
# - That check sees one direction only. It cannot find cases where the judge accepted something wrong.

# %% [markdown]
# ## 8. Limits of this analysis
#
# - **Intended use.** The README describes the dataset as intended for "diagnostic ASR evaluation, provider comparison, regression tracking, and per-entity risk analysis". This notebook stays inside that, and where it goes near the edge (section 7.7) it says so.
# - **Three versions.** This notebook analyses the October release. The public leaderboard is a separate run with different numbers for the systems it shares with that release, and those cannot be recomputed from published files (sections 3.2 and 7.8).
# - **Runs, not vendors.** Each result describes one run of one system at the settings the benchmark chose, which are recorded in the run metadata and differ between vendors. The streaming comparison in particular changes between the published files and the leaderboard.
# - **One judge.** Every result rests on one model's verdicts (gpt-5.5). The audit bounds its error at about 3% per detail for the systems it covers.
# - **300 recordings.** Margins are about 5.6 points. One planned comparison can detect a gap of roughly 9 points, and after correcting for every pair nothing under about 11 is separated.
# - **A snapshot.** Runs date from May to October 2026. Vendors change their models, so this is not a current ranking.
# - **Speakers.** The accent result is 10 speakers reading different scripts. It is a lead for a designed test with matched scripts and more speakers per accent.
# - **Manual choices.** The accent groups, the families of detail and the six-way reading of the universal misses are judgement calls made for this notebook. Each is defined in a cell above and can be changed.
# - **Text rules.** The written-form test and the out-of-list and plural-before-slash flags are simple rules and will mislabel some details. The plural pattern was found and tested on the same data.
# - **No audio.** Nothing here listened to a recording. The two "different reading" cases are inferences from transcripts.
# - **Many looks at one dataset.** The pairwise tests are corrected for multiple comparisons, and the batch against streaming contrasts are fixed by the data and corrected as their own family. The exploratory splits by family and by flag are not corrected, so they should be read as leads.
# - **Scope of the benchmark.** Clean, read, English speech. Nothing here extends to noisy lines, spontaneous speech or other languages.

# %% [markdown]
# ## 9. Reproducing this
#
# ```bash
# docker build -t voicecode-nb .
# docker run --rm -v "$PWD":/work voicecode-nb jupyter-nbconvert --to notebook --execute --inplace voicecode_errorbars.ipynb
# ```
#
# The image installs Python, R and their libraries from Debian's prebuilt packages. The first run downloads about 30 MB from
# the two pinned revisions into `data/raw/`; later runs reuse it. Random draws use a fixed seed, so the intervals are the same on
# every run. Tables are written to `outputs/` and charts to `figures/`.
#
# Data: VoiceCodeBench by Besimple AI (the non-audio material used here is under the MIT licence). Hugging Face `besimple-ai/voice-code-bench` at revision `8edfa398`;
# GitHub `openbenchmarks-labs/voice-code-bench` at commit `ee178c2b`.
