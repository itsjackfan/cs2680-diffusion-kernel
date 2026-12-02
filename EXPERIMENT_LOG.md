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


- 2026-11-30 00:17 `flash-kernel` [24181](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-1) [24182](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-8) [24230](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-1) [24231](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-8) [24232](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-1) [24233](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-kernel_eval-batch_size-8): introduce FlashAttn-style tiled and fused kernel across the softmax/posterior/categorical draw operations to improve memory usage and sampling speed
<!-- NOTES
Changes: FlashAttn-style softmax; tiled and online posterior sampling using one global noise draw and two passes for lse and sampling calculation for exact match; kernel written in fp64 + globally fused sampling kernel across all 3 steps
Expected: significantly reduced memory, but no significant change in latency
Results: peak memory dropped by 2.3x at batch 1 and 5.4x at batch 8; latency barely dropped and throughput increased by 60-70% for both
-->
- 2026-11-30 18:39 `flash-to-decorator` [25171](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-to-decorator_engine-hf_eval-batch_size-1) [25172](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-to-decorator_engine-hf_eval-batch_size-8) [25173](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-to-decorator_engine-hf_flash_eval-batch_size-1) [25174](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-flash-to-decorator_engine-hf_flash_eval-batch_size-8): modify profiling to match the `research-infra`-style decorator
<!-- NOTES
Changes: modify all profiling.py code to fit inside the decorator-style framework
Expected: no change in results; code change for cleanliness + profiling run before merging into main
Results: 
-->
- 2026-11-30 19:16 `sample-only-fasrc` [65109633](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-sample-only-fasrc): profile the sampling kernel using NCU on the FASRC cluster to determine what further optimisations can be made
<!-- NOTES
Changes: add FASRC launcher and sync to run one forward pass on NCU
Expected: no change in results overall, just more fine-grained information on how sampling kernel works
Results: generally compute-bound; fp32 and bf16 versions of the kernel are probably helpful
--> 
- 2026-12-01 16:59 `fp32-bf16-kernel` [27324](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_fp32_eval-genppl_eval-batch_size-1) [27325](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_fp32_eval-genppl_eval-batch_size-8) [27326](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_fp32_eval-profile_eval-batch_size-1) [27327](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_fp32_eval-profile_eval-batch_size-8) [27328](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_bf16_eval-genppl_eval-batch_size-1) [27329](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_bf16_eval-genppl_eval-batch_size-8) [27330](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_bf16_eval-profile_eval-batch_size-1) [27331](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_bf16_eval-profile_eval-batch_size-8) [65340227](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_fp32) [65340231](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/flash-sample-fp32-bf16-kernel_engine-hf_flash_bf16): add fp32 and bf16 versions of the flash-sample kernel to get closer to the ridge point on the given hardware
<!-- NOTES
Changes: introduce fp32 and bf16 versions of the flash-sample kernel
Expected: much closer to ridge point because more FLOPs are accessible given lower quantisation
Results: 
- standard bf16 (calculating in fp32 then converting directly) causes rounding errors and breaks the diffusion process in low alpha-difference regimes, causing token collapses
- no noticeable collapse in performance despite the fp64 implementation from the original Duo paper / model; DRAMATIC improvement in latency
--> 
- 2026-12-01 17:59 `quant-analysis`: analytical ablation comparing error ranges and potential inconsistencies across fp64, fp32, and bf16 kernels at inference-time
<!-- NOTES
Changes: no kernel changes; analytical runs only
Expected: lower bit width should mean less precision/higher error
Results: plots in cs2680:/shared/home/jaf7025/cs2680-diffusion-kernel/flash-sample/outputs/quant-analysis/; negligible error for both (0.14% and 0.75% respectively), and everything matches
--> 

## fusion (branch: fusion)
QUESTION: What further systems optimisations can we continue to make?
HYPOTHESIS: Further kernel optimisations will continue to help inference-side serving once ported from raw HF to vLLM.
- 2026-12-01 18:58 `cuda-graph` [27391](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-1) [27392](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-8) [27393](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-16) [27394](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-32) [27395](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-64) [27396](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-1) [27397](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-8) [27398](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-16) [27399](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-32) [27400](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-64) [65387770](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_eval-batch_size-1) [65387822](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_eval-batch_size-8) [65387829](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_eval-batch_size-32) [65387863](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_eval-batch_size-64) [27411](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-1) [27412](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-8) [27413](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-16) [27414](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_flash_bf16_eval-batch_size-32) [27415](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-1) [27416](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-8) [27417](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-16) [27418](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_engine-hf_graph_bf16_eval-batch_size-32) [65394593](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_eval-batch_size-1) [65394632](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_eval-batch_size-8) [65394675](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_eval-batch_size-32) [65394738](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-cuda-graph_eval-batch_size-64): fuse the CUDA graph to minimise kernel launches
<!-- NOTES
Changes: no kernel changes; capturing a CUDA graph to launch directly in one pass instead of eager launching
Expected: no change in results, slight improvement in terms of latency
Results: as expected
-->
- 2026-12-01 20:35 `max-fuse` [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_flash_bf16_eval-batch_size-1) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_flash_bf16_eval-batch_size-1) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_flash_bf16_eval-batch_size-8) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_flash_bf16_eval-batch_size-16) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_flash_bf16_eval-batch_size-32) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_flash_bf16_eval-batch_size-64) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_graph_bf16_eval-batch_size-1) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_graph_bf16_eval-batch_size-8) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_graph_bf16_eval-batch_size-16) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_graph_bf16_eval-batch_size-32) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_graph_bf16_eval-batch_size-64) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_bf16_eval-batch_size-1) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_bf16_eval-batch_size-8) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_bf16_eval-batch_size-16) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_bf16_eval-batch_size-32) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_bf16_eval-batch_size-64) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_graph_bf16_eval-batch_size-1) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_graph_bf16_eval-batch_size-8) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_graph_bf16_eval-batch_size-16) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_graph_bf16_eval-batch_size-32) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_engine-hf_fused_graph_bf16_eval-batch_size-64) [27420](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse) [65405760](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_eval-batch_size-1) [65405775](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_eval-batch_size-8) [65405814](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_eval-batch_size-32) [65405844](https://wandb.ai/jackfandev-harvard-university/cs2680-diffusion-kernel/runs/fusion-max-fuse_eval-batch_size-64): fuse as much as possible in order to minimise downtime for kernels/bubbles for kernel launch
<!-- NOTES
Changes: fuse all kernels for the preamble's residual + adaLN + modulate (used twice), RoPE, and MLPs; reduces kernel launches >5x
Expected: drastic improvement in latency at bit-exact math results
Results: DRAMATIC IMPROVEMENT deployment implementation is ready, nearly 2x speedup in terms of latency and increased throughput/decreased memory for larger batch sizes
-->

## deploy (branch: deploy)
QUESTION: can the HF engineering fixes we did be transferred over to deployment?
HYPOTHESIS: yes

- 2026-12-01 21:28 `deploy`: port all HF changes over to the fork of vLLM that we have and run the same profiling tests; none of the changes are experimental, we are ablating the serving engine that we have
<!-- NOTES
Changes: replace HF engine with vLLM inference engine; this is the final number needed for the blogpost
Expected: everything still works; latency numbers might change absolutely, but relatively / profiling-wise they should be the same
Results: yes, this is correct; vllm works almost as well as HF with minor overhead from the serving system itself
-->