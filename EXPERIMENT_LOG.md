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
