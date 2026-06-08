models=(

  #"t5-small"
  #"google/flan-t5-small"
  #"google/flan-t5-base"
  "google/flan-t5-large"
  "microsoft/Phi-3-mini-4k-instruct"
  "HuggingFaceTB/SmolLM2-1.7B-Instruct"
  "Qwen/Qwen3-30B-A3B-Instruct-2507"
  "Qwen/Qwen3-4B-Instruct-2507"
  "Qwen/Qwen2.5-1.5B-Instruct"
  "Qwen/Qwen2.5-3B-Instruct"
  "Qwen/Qwen3-235B-A22B-Instruct-2507"
)

echo "Submitting jobs for:"
for m in "${models[@]}"; do echo " - $m"; done

for m in "${models[@]}"
do
  job_name=$(echo "$m" | awk -F'/' '{print $NF}')
  sbatch --job-name="$job_name" run.sh "$m"
done