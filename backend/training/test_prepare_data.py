"""Run from backend/training with:  python -m unittest test_prepare_data"""
import unittest
from pathlib import Path

from prepare_data import ImageRecord, PhotoGroup, SplitMaker, StageReport, StageSpec


def group(name: str) -> str:
    return PhotoGroup.of("x", Path(name))


class PhotoGroupTests(unittest.TestCase):
    def test_copies_share_a_group(self):
        same = [
            ("abc___RS_LB 4640.JPG", "abc___RS_LB 4640_180deg.JPG"),
            ("abc___RS_LB 4640.JPG", "abc___RS_LB 4640_new30degFlipLR.JPG"),
            ("abc___RS_NLB 3853 copy.jpg", "abc___RS_NLB 3853 copy_flipTB.jpg"),
            ("20180424164428.jpg", "20180424164428_0_1338.png"),
            ("45973ecf_t.jpeg", "45973ecf_t_0_2157.png"),
            ("aug_2_93h.jpg", "aug_4_93h.jpg"),
            ("000051871_jpg.rf.fffd6b6e.jpg", "000051871_jpg.rf.3fa124b8.jpg"),
            ("leaf 12 (Custom).jpg", "leaf 12.jpg"),
        ]
        for a, b in same:
            self.assertEqual(group(a), group(b), (a, b))

    def test_different_photos_stay_apart(self):
        different = [
            ("Corn_Common_Rust (1).jpg", "Corn_Common_Rust (2).jpg"),
            ("IMG_20240108_235007_102_700_700.jpg", "IMG_20240108_235007_338_700_700.jpg"),
            ("IMG_20240108_235007.jpg", "IMG_20240108_235008.jpg"),
            ("(1).jpg", "(10).jpg"),
            ("CitrusCanker(1).jpg", "CitrusCanker(2).jpg"),
        ]
        for a, b in different:
            self.assertNotEqual(group(a), group(b), (a, b))


class SplitTests(unittest.TestCase):
    def records(self):
        recs = []
        for label in ("a", "b"):
            for i in range(50):
                recs.append(ImageRecord(Path(f"{label}{i}.jpg"), label, "train"))
                recs.append(ImageRecord(Path(f"{label}{i}_flipLR.jpg"), label, "train"))
        recs.append(ImageRecord(Path("a0_90deg.jpg"), "a", "test"))      # copy of a train photo
        recs.append(ImageRecord(Path("a999.jpg"), "a", "test"))
        return recs

    def test_copies_of_train_photos_leave_test(self):
        report = StageReport("t")
        spec = StageSpec("t", "t", [], {}, val_from_train=0.1)
        recs = SplitMaker().apply(spec, self.records(), report)
        self.assertEqual(report.leaked_removed, 1)
        self.assertNotIn("a0_90deg.jpg", [r.path.name for r in recs])

    def test_a_photo_and_its_copies_stay_in_one_split(self):
        spec = StageSpec("t", "t", [], {}, val_from_train=0.1, test_from_train=0.1)
        recs = SplitMaker().apply(spec, self.records(), StageReport("t"))
        splits = {}
        for r in recs:
            splits.setdefault(r.group, set()).add(r.split)
        self.assertTrue(all(len(s) == 1 for s in splits.values()))
        for label in ("a", "b"):
            for split in ("train", "val", "test"):
                self.assertTrue(any(r.label == label and r.split == split for r in recs), (label, split))


if __name__ == "__main__":
    unittest.main()
