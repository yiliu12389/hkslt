set -e
NAME=$1; N=$2; SCRIPT=$3; shift 3
ROOT=/mnt/users_home/cpii.local/yliu/sign_align
mkdir -p "$ROOT/logs" "$ROOT/checkpoints/$NAME"

cat > "/tmp/_slurm_$NAME.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=$NAME
#SBATCH --partition=gemini
#SBATCH --account=wu-team
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --gres=gpu:H100:$N
#SBATCH --output=$ROOT/logs/$NAME.log
#SBATCH --error=$ROOT/logs/$NAME.err
#SBATCH --open-mode=append
#SBATCH --time=1-00:00:00

cd $ROOT/scripts
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SIGN_SAMPLE_BUDGET=${SIGN_SAMPLE_BUDGET:-2}
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=$ROOT/logs/nccl_trace_$NAME
if [ "$N" -gt 1 ]; then
  /mnt/users_home/cpii.local/yliu/sign_env_h100/bin/torchrun \
    --standalone --nproc_per_node=$N $SCRIPT \
    --out $ROOT/checkpoints/$NAME --gpus $N $@
else
  /mnt/users_home/cpii.local/yliu/sign_env_h100/bin/python $SCRIPT \
    --out $ROOT/checkpoints/$NAME --gpus $N $@
fi
EOF
chmod +x "/tmp/_slurm_$NAME.sh"
sbatch "/tmp/_slurm_$NAME.sh"
