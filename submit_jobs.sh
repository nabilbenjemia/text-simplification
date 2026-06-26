models=(
  "Qwen/Qwen3.5-2B"
)

adapters=(
  "src/finetuning/outputs/qwen3.5-lora-2epoch"
  "src/finetuning/outputs/qwen3.5-lora-2epoch-LR1e-4"
  "src/finetuning/outputs/qwen3.5-lora-2epoch-LR5e-5"
  "src/finetuning/outputs/qwen3.5-lora-3epoch"
  "src/finetuning/outputs/qwen3.5-lora-3epoch-LR1e-4"
  "src/finetuning/outputs/qwen3.5-lora-3epoch-LR5e-5"
)

echo "Submitting jobs for:"
for m in "${models[@]}"; do echo " - $m"; done

for a in "${adapters[@]}"
do
  job_name=$(echo "$a" | awk -F'/' '{print $NF}')
  sbatch --job-name="$job_name" run.sh "$m" "$a"
done