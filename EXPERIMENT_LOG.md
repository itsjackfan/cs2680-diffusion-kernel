# Experiment log

## baseline (branch: baseline)
QUESTION: can I get the code working
HYPOTHESIS: I can get the code working

- 2026-11-19 16:59 `baseline-smoke` `baseline-smoke-vllm`: baseline smoke on Duo infra + kernels
<!-- NOTES
Changes: hello world
Expected: hello
Results: successful
-->    
- 2026-11-21 22:26 `baseline-profile`: baseline profile on vLLM and HuggingFace on standard Duo checkpoint; tracking latency, memory usage, arithmetic intensity, memory/compute-boundedness, overall pretraining-metrics model performance
<!-- NOTES
Changes: N/A
Expected: standard performance and latency with significant memory peaks and inefficiencies, specifically in the full-vocab softmax calculation
Results: yes, memory-bound indeed
-->

## flash-sample (branch: flash-sample)
QUESTION: can we improve performance to be less memory-bound by improving the sampling kernel?
HYPOTHESIS: replacing the memory-bound kernel with an online softmax and sample in the same way FlashAttention does will drastically improve memory bandwidth and reduce sampling speed

- 2026-11-30 00:17 `flash-kernel` [24181](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-1) [24182](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-8) [24230](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-1) [24231](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-8): introduce FlashAttn-style tiled and fused kernel across the softmax/posterior/categorical draw operations to improve memory usage and sampling speed
<!-- NOTES
Changes: FlashAttn-style softmax; tiled and online posterior sampling using one global noise draw and two passes for lse and sampling calculation for exact match; kernel written in fp64
Expected: significantly reduced memory, but no significant change in latency
-->