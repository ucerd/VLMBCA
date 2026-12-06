"""Verify the exact published-in-revision audit values against the raw input."""
import json
from repository_audit import ROOT, audit

def main():
    actual = audit(ROOT/"annotations/conversations.jsonl")
    saved = json.loads((ROOT/"audit/audit_results.json").read_text())
    assert actual == saved, "Regenerated audit output differs from saved JSON."
    assert (actual["records"], actual["unique_ids"], actual["unique_filenames"], actual["classes"], actual["conforming_records"]) == (16501,16501,592,10,16497)
    assert actual["invalid_format_ids"] == [856,10801,14182,15392]
    assert actual["illustrative_row_split"] == dict(train_records=14025,test_records=2476,train_filenames=592,test_filenames=588,overlapping_test_filenames=588,test_records_with_seen_filename=2476)
    b = actual["filename_disjoint_metadata_control"]
    assert (b["train_filenames"],b["test_filenames"],b["overlap"],b["correct"]) == (503,89,0,54)
    assert [round(100*b[k],2) for k in ("accuracy","balanced_accuracy","macro_f1")] == [60.67,60.00,50.92]
    assert b["confusion_matrix"] == [[9,0,0,0,0,0,0,0,0,0],[0,9,0,0,0,0,0,0,0,0],[0,0,0,9,0,0,0,0,0,0],[0,0,0,9,0,0,0,0,0,0],[0,0,0,0,9,0,0,0,0,0],[0,8,0,0,0,0,0,0,0,0],[0,0,0,9,0,0,0,0,0,0],[0,0,0,0,0,0,0,9,0,0],[0,0,0,0,0,0,0,0,9,0],[0,0,0,9,0,0,0,0,0,0]]
    print("PASS: exact audit counts, split, metrics, and confusion matrix match the revision.")

if __name__=="__main__":
    main()
