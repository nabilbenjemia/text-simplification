models=(
  "Qwen/Qwen3.5-2B"
)

adapters=(
  "src/finetuning/outputs/qwen3.5-lora-2epoch-LR0.0001-bs4-gradacc4-maxlen512"
  "src/finetuning/outputs/qwen3.5-lora-2epoch-LR5e-05-bs4-gradacc4-maxlen512"
  "src/finetuning/outputs/qwen3.5-lora-3epoch-LR0.0002-bs4-gradacc4-maxlen512"
)

echo "Submitting jobs for:"
#for m in "${models[@]}"; do echo " - $m"; done

for m in "${models[@]}"
do
  for a in "${adapters[@]}"
  do
    job_name=$(basename "$a")
    sbatch --job-name="$job_name" run.sh "$m" "$a"
  done
done