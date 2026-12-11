#!/usr/bin/env bash
# Explicit topology for the course's reserved v6e-1 single-chip VM only.
# The course image's tpu-env metadata omits ACCELERATOR_TYPE. XLA officially
# supports these environment-based topology fields (TPU_SKIP_MDS_QUERY).
export PJRT_DEVICE=TPU
export TPU_SKIP_MDS_QUERY=1
export TPU_ACCELERATOR_TYPE=v6e-1
export TPU_VISIBLE_CHIPS=0
export TPU_PROCESS_BOUNDS=1,1,1
export TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
export CLOUD_TPU_TASK_ID=0
export TPU_WORKER_HOSTNAMES=localhost
