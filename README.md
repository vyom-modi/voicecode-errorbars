# How much of a speech-to-text leaderboard is real?

A statistical re-reading of [VoiceCodeBench](https://huggingface.co/datasets/besimple-ai/voice-code-bench), using only the files its authors published. No model or vendor API is called anywhere.

VoiceCodeBench asks whether a speech-to-text system writes down exact details (emails, phone numbers, file paths) when someone says them out loud. It has 300 recordings, 1,482 details and, in its October 2026 release, 23 systems. It publishes what every system wrote for every recording along with the verdict on every detail. That is 34,086 verdicts, enough to ask questions a ranked table cannot answer.

Everything is in one notebook: [`voicecode_errorbars.ipynb`](voicecode_errorbars.ipynb).

The findings are written up in plain language in the article [How much of a speech-to-text leaderboard is real?](https://vyom-modi.medium.com/how-much-of-a-speech-to-text-leaderboard-is-real-20dfa836f2bd).

## What it finds

**The top three cannot be told apart.** Two systems get 206 of 300 recordings fully right and a third gets 203. On the recordings where the top two disagree the split is 25 to 25, and the differences among the three are within about 5 points either way. Each score carries a margin of about 5.6 points. Among the 22 systems with complete transcripts there are 231 pairs: a strict correction (Holm) separates 111 and leaves 120, and a looser one (Benjamini-Hochberg) separates 152.

![Task success with 95% intervals](figures/fig1_leaderboard.png)

**300 recordings confirm gaps of about 9 to 11 points.** A single planned comparison can detect about 9 points. After correcting for every pair, nothing under about 11 is separated. Detecting a 5-point gap needs about 900 recordings.

**Streaming is not automatically worse.** In the published runs, of the eight vendors with complete transcripts in both modes: Deepgram loses 7 points and Google 10 under the same model name, xAI and Meta show no measurable difference, ElevenLabs loses 21 and AssemblyAI 24 with a differently named streaming model, and OpenAI's streaming model is 8 points ahead of its batch model. These describe these runs. The public leaderboard, a later run, shows smaller losses for ElevenLabs and Google.

![Batch against streaming for the same vendor](figures/fig3_batch_vs_streaming.png)

**The ranking does not tell you who writes the value out.** The judge accepts a detail when it can be recovered from the transcript. Counting only whether the written form is already there (ignoring case), the two systems tied for first have it for 13% and 16% of details, and the system ranked seventh for 72%. Systems higher on the board tend to write the value out less often (rank correlation -0.48, interval -0.75 to -0.08). This compares systems as the benchmark configured them, and formatting settings differ between vendors.

![What the judge accepted against the written form being present](figures/fig7_judge_vs_written.png)

**Some items defeat every system.** 41 of the 300 recordings are fully right for none of the 23 systems, and 35 details are missed by all of them. About a third of those lose a plural "s" before the word "slash" ("tests slash auth" becomes `test/auth`).

**The public leaderboard is a separate run.** For the 16 systems that can be compared, the leaderboard and the verdicts published alongside it differ by 3.6 points on average and 12.7 at most, and nine systems change rank. This is already reported in two open issues on the benchmark's repository. The notebook adds one check: word error rate involves no judge, yet only 1 of 15 comparable systems has the same word error rate on the leaderboard as in the published transcripts. Where it barely moves, task success differs by 2.3 points at most. The large differences coincide with changed transcripts.

![The public leaderboard against the published verdicts](figures/fig6_table_vs_files.png)

The notebook also covers capture rate by kind of detail, a mixed-effects model of where the variation sits, an accent pattern that rests on too few speakers to headline, and two checks on the judge.

## Which data

The benchmark's results exist in three public versions, and the notebook keeps them apart:

| Version | Where | Systems | Used for |
|---|---|---|---|
| October 2026 files | Hugging Face `besimple-ai/voice-code-bench`, revision `8edfa398` | 23 | Every finding |
| August 2026 files | GitHub `openbenchmarks-labs/voice-code-bench`, commit `ee178c2b` | 17 | Comparison only |
| Leaderboard page | openbenchmarks.com, read on 26 December 2026 | 17 | Comparison only |

The 12 systems present in both sets of files have identical transcripts and verdicts. The notebook checks at run time whether either source has published anything newer than the pinned revision; on 26 December 2026 neither had.

## How the notebook is laid out

| Layer | What happens |
|---|---|
| Collection | Downloads 48 files from the two pinned revisions and verifies each against the hash its host records |
| Validation | Checks coverage and reconciles the files against the published figures |
| Pre-processing | Builds one row per system, recording and detail |
| Normalisation | Groups labels, normalises text, standardises numeric covariates |
| Exploration | Composition of the recordings, speakers and details |
| Analysis | Charts and written observations for each finding |
| Limits | What this data cannot show |

## Run it

You need Docker. Nothing else is installed on your machine.

```bash
./run.sh
```

Or by hand:

```bash
docker build -t voicecode-nb .
docker run --rm -v "$PWD":/work voicecode-nb jupyter-nbconvert --to notebook --execute --inplace voicecode_errorbars.ipynb
```

The first run downloads about 30 MB into `data/raw/`. Later runs reuse it. Random draws use a fixed seed, so the intervals are the same on every run. It takes about 25 minutes on two cores, most of it the mixed-effects model.

## Files

| Path | What it is |
|---|---|
| `voicecode_errorbars.ipynb` | The executed notebook, with charts and observations |
| `notebook_src.py` | The notebook's source in plain text. Edit this, then run `python3 tools/make_notebook.py notebook_src.py voicecode_errorbars.ipynb` |
| `vcb_utils.py` | Intervals, paired tests, multiple-comparison corrections, text matching, chart style |
| `outputs/leaderboard_wer_check.csv` | The word-error-rate check on the leaderboard |
| `glmm.R` | The mixed-effects logistic model (lme4) |
| `outputs/` | Every table behind the findings, as CSV |
| `figures/` | Every chart, as PNG |
| `Dockerfile`, `run.sh` | The environment and the one-line runner |

## Methods in brief

- Wilson intervals for each score, and paired bootstrap intervals for differences
- Exact McNemar tests for pairs of systems on the same recordings, with Holm and Benjamini-Hochberg corrections
- Bootstraps that resample whole recordings and whole speakers
- A mixed-effects logistic model with random effects for detail, recording, speaker and kind of detail
- A permutation test and leave-one-speaker-out check for the accent pattern

## Limits

- Each number describes one run of one system at the settings the benchmark chose
- One judge model, at one point in time
- 300 recordings, with margins of about 5.6 points
- Runs from May to October 2026 at provider defaults, so this is not a current ranking
- Clean, read, English speech
- No audio was listened to
- The pairwise tests are corrected for multiple comparisons. The exploratory splits are not

## Data and credit

Data: VoiceCodeBench by Besimple AI, used under its MIT licence for non-audio material. Public leaderboard by Openbenchmarks. The data is not copied into this repository. The notebook fetches it from the two sources named above.

None of this would be possible if the maintainers had published only a leaderboard. They published every transcript and every verdict.
