"""CS2680 course cluster (SLURM over `ssh cs2680`). Humans only, from any local checkout:
`uv run python -m research_infra.launch <ablation> "<hydra overrides>"` after `uv run python -m research_infra.sync`."""
import os
import re
import shlex
import subprocess
from pathlib import PurePosixPath

from research_infra.launch import Cluster, Run, git
from research_infra.hydra_compose import compose

F = "/third_party/vllm"


class CS2680(Cluster):
    project = "cs2680-diffusion-kernel"
    root = PurePosixPath("/shared/home")
    user = "jaf7025"
    host = "cs2680"
    # files the editable vLLM fork install writes into its tree on the cluster; excluded paths survive --delete
    rsync_filters = ("--exclude=/.venv.lock", f"--exclude={F}/build", f"--exclude={F}/**.so",
                     f"--exclude={F}/vllm/_version.py", f"--include={F}/vllm/vllm_flash_attn/__init__.py",
                     f"--include={F}/vllm/vllm_flash_attn/flash_attn_interface.py",
                     f"--exclude={F}/vllm/vllm_flash_attn/*", f"--exclude={F}/vllm/third_party/triton_kernels",
                     f"--exclude={F}/vllm/third_party/flashmla/flash_mla_interface.py",
                     f"--exclude={F}/vllm/third_party/deep_gemm", f"--exclude={F}/vllm/third_party/fmha_sm100",
                     f"--exclude={F}/vllm/third_party/tml_fa4", f"--exclude={F}/vllm/vllm-rs")

    def ssh(self, cmd, input=None) -> str:
        return subprocess.run(["ssh", "-o", "BatchMode=yes", self.host, cmd], input=input, text=True,
                              capture_output=True, check=True).stdout

    def compose(self, run: Run):
        cfg = compose(run.worktree / "configs", self.config_name, run.overrides)
        cfg.git.vllm = git(run.worktree / "third_party/vllm", "rev-parse", "HEAD")
        return cfg

    def check_synced(self, exp, commit):
        synced = (self.read_text(self.code_dir(exp) / ".gitinfo") or "").split()
        if synced[1:] != [commit]:
            raise SystemExit(f"{self.host}:{self.code_dir(exp)} is not at {commit}; run "
                             "`uv run python -m research_infra.sync` from the worktree.")

    def command(self, run):
        s = run.cfg.slurm
        if s.jobid:  # one step in a held `salloc --no-shell` allocation: no node boot; backgrounded so ssh returns
            # --propagate=NONE: the login shell's `ulimit -v` (2 GB) must not reach the step (torch fails to map)
            step = shlex.join(["srun", f"--jobid={s.jobid}", "--propagate=NONE", "--nodes=1", "--ntasks=1", "--gres=gpu:1", "--exact",
                               "--cpus-per-task=8", f"--mem={s.mem}", f"--job-name={run.name}",
                               f"--export=ALL,DK_CODE_DIR={run.code_dir}", f"--output={run.out_dir}/slurm-%j.%s.out",
                               "bash", "compute/run.sbatch", str(run.out_dir / "config.yaml")])
            # the subshell exits at once: nothing holds ssh's stdout, so submit() returns while the step waits/runs
            return f"(nohup {step} </dev/null >/dev/null 2>&1 &); echo {s.jobid}"
        return shlex.join(["sbatch", "--parsable", f"--job-name={run.name}", f"--partition={s.partition}", f"--mem={s.mem}", f"--output={run.out_dir}/slurm-%j.out",
                           "compute/run.sbatch", str(run.out_dir / "config.yaml")])

    def submit(self, run):
        return self.ssh(f"cd {run.code_dir} && {self.command(run)}").strip().split(";")[0]

    def link(self, run, job_id):
        wandb_id = re.sub(r"[^\w-]", "-", f"{run.exp}-{run.name}")
        return f"https://wandb.ai/{run.cfg.wandb.entity}/{run.cfg.wandb.project}/runs/{wandb_id}"

    def read_text(self, path):
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", self.host, f"cat {path}"], text=True, capture_output=True)
        return out.stdout if out.returncode == 0 else None

    def write_text(self, path, text):
        self.ssh(f"mkdir -p {PurePosixPath(path).parent} && cat > {path}", input=text)

    def rmtree(self, path):
        self.ssh(f"rm -rf {path}")

    def symlink(self, target, link):
        self.ssh(f"mkdir -p {target} {PurePosixPath(link).parent} && (test -e {link} || ln -s {target} {link})")


class FASRC(CS2680):
    root = PurePosixPath("/n/holylabs/ydu_lab/Lab")
    user = "jfan425"
    host = "fasrc"
    rsync_filters = (f"--exclude={F}",)  # HF engine only (no vLLM install in run_fasrc.sbatch); ~7k small files

    def command(self, run):
        export = [f"--export=ALL,PROFILE_NCU={run.cfg.ncu}"] if run.cfg.ncu else []
        return shlex.join(["sbatch", "--parsable", f"--job-name={run.name}", "--partition=kempner_rtx",
                           "--account=kempner_ydu_lab", "--gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1",
                           "--cpus-per-gpu=16", "--mem-per-gpu=160G", "--time=00:30:00",
                           f"--output={run.out_dir}/slurm-%j.out", *export, "compute/run_fasrc.sbatch",
                           str(run.out_dir / "config.yaml")])


CLUSTER = FASRC() if os.environ.get("DK_CLUSTER") == "fasrc" else CS2680()
