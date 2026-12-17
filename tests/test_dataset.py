import csv

import pytest
from PIL import Image

import ccds.dataset as dataset
from ccds.modeling.train import load_image_records, split_records


# helper that makes a tiny fake image + metadata csv so we dont need the real data
def make_metadata(tmp_path, rows):
    image_dir = tmp_path / "raw"
    image_dir.mkdir()
    metadata_path = tmp_path / "metadata.csv"
    with open(metadata_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "class"])
        for filename, label in rows:
            writer.writerow([filename, label])
    return metadata_path, image_dir


def test_load_image_records_reads_labels(tmp_path):
    metadata_path, image_dir = make_metadata(tmp_path, [("a.jpg", 0), ("b.jpg", 1)])
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (8, 8)).save(image_dir / name)

    records = load_image_records(metadata_path, image_dir)

    assert records == [(image_dir / "a.jpg", 0), (image_dir / "b.jpg", 1)]


def test_load_image_records_skips_missing_images(tmp_path):
    metadata_path, image_dir = make_metadata(tmp_path, [("a.jpg", 0), ("missing.jpg", 1)])
    Image.new("RGB", (8, 8)).save(image_dir / "a.jpg")

    with pytest.warns(RuntimeWarning):
        records = load_image_records(metadata_path, image_dir)

    assert records == [(image_dir / "a.jpg", 0)]


def test_load_image_records_needs_class_column(tmp_path):
    metadata_path = tmp_path / "metadata.csv"
    metadata_path.write_text("filename\na.jpg\n")

    with pytest.raises(ValueError):
        load_image_records(metadata_path, tmp_path)


def test_load_image_records_missing_metadata(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image_records(tmp_path / "nope.csv", tmp_path)


def test_split_records_is_stratified_70_15_15(tmp_path):
    records = [(tmp_path / f"{i}.jpg", i % 2) for i in range(40)]

    train, validation, test = split_records(records, seed=42)

    assert len(train) == 28 and len(validation) == 6 and len(test) == 6
    # every split should have both classes
    for part in (train, validation, test):
        assert {label for _, label in part} == {0, 1}


def test_split_records_same_seed_same_split(tmp_path):
    records = [(tmp_path / f"{i}.jpg", i % 2) for i in range(40)]

    assert split_records(records, seed=42) == split_records(records, seed=42)


# fake s3 client so the download test doesnt need internet
class FakeS3:
    def __init__(self):
        self.keys = []

    def download_file(self, bucket, key, output_path):
        self.keys.append(key)
        if "broken" in key:
            raise Exception("not found")
        with open(output_path, "wb") as f:
            f.write(b"image")


def test_download_files_from_metadata_counts(tmp_path, monkeypatch, capsys):
    metadata_path, output_dir = make_metadata(
        tmp_path, [("new.jpg", 0), ("already_there.jpg", 1), ("broken.jpg", 1)]
    )
    (output_dir / "already_there.jpg").write_bytes(b"old")
    fake_s3 = FakeS3()
    monkeypatch.setattr(dataset, "_setup_s3_client", lambda: fake_s3)

    dataset.download_files_from_metadata(metadata_path, output_dir, "images/raw/")

    assert (output_dir / "new.jpg").read_bytes() == b"image"
    assert sorted(fake_s3.keys) == ["images/raw/broken.jpg", "images/raw/new.jpg"]
    assert "Downloaded 1 images, skipped 1 existing, failed 1" in capsys.readouterr().out
