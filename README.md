# Slurm Quick Reference

## View available partitions and node status

```bash
sinfo
```

Shows:

* available partitions
* node states (`idle`, `mix`, `alloc`, etc.)
* available compute resources

Common node states:

| State   | Meaning                            |
| ------- | ---------------------------------- |
| `idle⭐`  | Node is free and available         |
| `mix⭐`   | Node is partially used             |
| `alloc` | Node is fully allocated            |
| `drain` | Node is being taken out of service |
| `down`  | Node is unavailable                |

---

## Submit a job

```bash
sbatch run.slurm
```

Submits the job defined in `run.slurm` to the Slurm scheduler.

---

## View my jobs

```bash
squeue -u $USER
```

Shows:

* running jobs
* pending jobs
* job IDs
* job states

Common job states:

| State | Meaning                    |
| ----- | -------------------------- |
| `PD`  | Pending (waiting in queue) |
| `R`   | Running                    |
| `CG`  | Completing                 |
| `CD`  | Completed                  |
| `F`   | Failed                     |

---

## Inspect a job

```bash
scontrol show job <JOB_ID>
```

Displays detailed information about a job.

Useful fields:

```text
JobState=RUNNING
Reason=None
```

or

```text
JobState=PENDING
Reason=Priority
```

---

## Estimate when a pending job will start

```bash
squeue --start -j <JOB_ID>
```

Shows the scheduler's estimated start time.

---

## Monitor job output

```bash
tail -f slurm-<JOB_ID>.out
```

Streams the job log in real time.

Useful for monitoring:

* model downloads
* CUDA detection
* evaluation progress
* errors

---

## Cancel a job

```bash
scancel <JOB_ID>
```

Stops a running or pending job.

---

## Check GPU availability

Inside an allocated GPU job:

```bash
nvidia-smi
```

Shows:

* GPU model
* GPU memory usage
* running GPU processes

---

## Useful Python checks

Verify that your code is using the GPU:

```python
import torch

print("CUDA available:", torch.cuda.is_available())
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
```

Expected output on a GPU node:

```text
CUDA available: True
Device: cuda
```

---

# Typical Workflow

## 1. Check available partitions

```bash
sinfo
```

## 2. Submit job

```bash
sbatch run.slurm
```

## 3. Monitor queue

```bash
squeue -u $USER
```

## 4. Watch logs

```bash
tail -f slurm-<JOB_ID>.out
```

## 5. Cancel if necessary

```bash
scancel <JOB_ID>
```
