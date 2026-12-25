import zipfile
z = zipfile.ZipFile(r"d:\论文\journal_v1\journal_v1_code.zip", "w", zipfile.ZIP_DEFLATED)
z.write(r"d:\论文\journal_v1\eval_equal_budget_gating.py", "eval_equal_budget_gating.py")
z.write(r"d:\论文\journal_v1\src\s2_mrag_journal.py", "src/s2_mrag_journal.py")
z.close()
print("ZIP_3B_PACKED_OK")