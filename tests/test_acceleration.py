"""GPU routing and failure isolation without requiring a physical GPU in CI."""
import numpy as np
import pytest

from mediaking import acceleration
from mediaking.service import MediaService, ServiceError


class Model:
    image_path = "image_fp16.onnx"
    image_session = object()
    variant = "fp16"

    def __init__(self):
        self.cpu_batches = []

    def proc(self, images, **kwargs):
        return {"pixel_values": np.array(images)}

    def images(self, images):
        self.cpu_batches.append(len(images))
        return np.eye(512, dtype=np.float32)[images]

    @staticmethod
    def _norm(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


class GPU:
    def run(self, _, feed):
        return [np.eye(512, dtype=np.float32)[feed["pixel_values"].astype(int)]]


def test_gpu_auto_validation_switch_and_search_isolation(monkeypatch):
    monkeypatch.setattr(acceleration, "_session", lambda path: GPU())
    model = Model()
    device = acceleration.IndexDevice()
    for _ in range(2):
        np.testing.assert_array_equal(device.images(model, [2, 3]).argmax(1), [2, 3])
    assert model.cpu_batches == [1]
    assert device.status()["device"].startswith("GPU")
    model.images([2, 3])  # direct calls remain on CPU
    device.configure(False)
    device.images(model, [2, 3])
    assert model.cpu_batches == [1, 2, 2]
    assert device.status()["device"] == "CPU"
    device.configure(True)
    device.images(model, [2, 3])
    assert model.cpu_batches[-1] == 1


@pytest.mark.parametrize("failure", ["unavailable", "runtime", "nan", "zero", "shape", "drift"])
def test_bad_output_retries_whole_batch_and_stays_on_cpu(monkeypatch, failure):
    calls = []

    class Broken:
        def run(self, *args):
            if failure == "runtime":
                raise RuntimeError("device lost")
            if failure == "shape":
                return [np.ones((2, 128))]
            if failure == "drift":
                return [np.eye(512)[[0, 1]]]
            return [np.full((2, 512), np.nan if failure == "nan" else 0.)]

    def create(path):
        calls.append(path)
        if failure == "unavailable":
            raise RuntimeError("no adapter")
        return Broken()

    monkeypatch.setattr(acceleration, "_session", create)
    device, model = acceleration.IndexDevice(), Model()
    for _ in range(2):
        assert device.images(model, [2, 3]).argmax(1).tolist() == [2, 3]
    assert len(calls) == 1
    assert device.status()["reason"] and device.status()["device"] == "CPU"
    assert model.cpu_batches[-2:] == [2, 2]


def test_index_setting_survives_restart(tmp_path):
    path = tmp_path / "index.db"
    service = MediaService(path, auto_index_minutes=0)
    assert service.queue_status()["index_gpu"]["enabled"]
    with pytest.raises(ServiceError):
        service.set_index_gpu("no")
    service.set_index_gpu(False)
    assert not MediaService(path, auto_index_minutes=0).queue_status()["index_gpu"]["enabled"]
