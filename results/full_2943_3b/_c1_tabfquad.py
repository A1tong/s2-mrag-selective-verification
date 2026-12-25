import os, subprocess, sys
env = os.environ.copy()
env["PYTHONPATH"] = "/content/journal_v1"
cmd = [
    sys.executable, "-u", "/content/journal_v1/eval_equal_budget_gating.py",
    "--run_gpu_eval", "--resume", "--dtype", "auto",
    "--backbone_id", "vidore/colqwen2.5-v0.2",
    "--verifier_id", "Qwen/Qwen2.5-VL-3B-Instruct",
    "--eta", "0.75", "--omega", "0.45",
    "--datasets", "vidore/tabfquad_test_subsampled",
    "--stop_after_query", "0",
    "--cache_dir", "/content/out/full_caches_3b",
    "--output_dir", "/content/out/full_2943_3b",
]
p = subprocess.Popen(cmd, cwd="/content/journal_v1", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    if "it/s]" in line or "s/it]" in line or "examples/s]" in line:
        if "100%" in line:
            print(line.strip(), flush=True)
    else:
        print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"3B Chunk failed for vidore/tabfquad_test_subsampled (rc={rc})")
print("CHUNK_3B_DONE_OK:vidore/tabfquad_test_subsampled:0", flush=True)