import json, pathlib, zipfile
out_dir = pathlib.Path(r"d:\论文\journal_v1\results\full_2943")
for fn in ["colqwen2_docvqa_test_subsampled_full_per_query_all_scores.jsonl", "colqwen2_tatdqa_test_full_per_query_all_scores.jsonl"]:
    p = out_dir / fn
    lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    valid = []
    for i, l in enumerate(lines):
        try:
            obj = json.loads(l)
            if obj.get("q_idx") == i:
                valid.append(l)
            else:
                break
        except Exception:
            break
    if len(valid) != len(lines):
        p.write_text("\n".join(valid) + "\n", encoding="utf-8")
    print(f"VALIDATED {fn}: {len(valid)} clean records")

z = zipfile.ZipFile(r"d:\论文\journal_v1\journal_v1_code.zip", "w", zipfile.ZIP_DEFLATED)
z.write(r"d:\论文\journal_v1\eval_equal_budget_gating.py", "eval_equal_budget_gating.py")
z.write(r"d:\论文\journal_v1\src\s2_mrag_journal.py", "src/s2_mrag_journal.py")
z.close()
print("ZIP_PACKED_OK")