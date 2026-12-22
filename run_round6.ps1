# Review round 6: rebuild every result without the edge-tts/gTTS audio, with SeamlessM4T and IndicSynth.
# Run from the repository folder with the .venv active and $env:HF_TOKEN set (Kathbath is gated):
#     .\run_round6.ps1        (everything is also written to logs\round6.log)
# It stops at the first failing step; fix the problem and run it again (finished work is skipped).

$steps = @(
  "python round6_open.py seamless",
  "python round6_open.py external",
  "python round6_open.py splits",
  "python make_extra_splits.py",
  "python round4.py fleurs",
  "python round5_lowpass.py make",
  "python round5_lp_matched.py make",
  "python prep.py",
  "python extract_ssl.py --clean-only",
  "python extract_ssl.py --pad none --tag xlsrnopad --clean-only",
  "python extract_whisper.py --clean-only",
  "python rescore_open.py",
  "python summarize.py",
  "python score_extra.py",
  "python score_ood.py",
  "python score_dev.py",
  "python round3.py score",
  "python round3.py oppoints",
  "python round3.py partitions",
  "python textmatched.py",
  "python round4.py score",
  "python round6_score.py",
  "python round5.py prompts",
  "python round5.py nuisance",
  "python round5_lowpass.py score",
  "python round5_lp_matched.py train",
  "python review_analysis.py",
  "python review2_analysis.py",
  "python review3_analysis.py",
  "python review5_analysis.py"
)
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\round6.log"
foreach ($s in $steps) {
  "`n===== $(Get-Date -Format 'HH:mm:ss')  $s =====" | Tee-Object -FilePath $log -Append
  cmd /c "$s 2>&1" | Tee-Object -FilePath $log -Append
  if ($LASTEXITCODE -ne 0) { "`nSTOPPED: '$s' failed (exit $LASTEXITCODE). See $log." | Tee-Object -FilePath $log -Append; exit 1 }
}
"`nALL STEPS DONE $(Get-Date -Format 'HH:mm:ss')" | Tee-Object -FilePath $log -Append
