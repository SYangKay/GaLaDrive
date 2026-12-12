import copy
from functools import partial
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from galadrive.config import load_config
from galadrive.training import engine
from galadrive.training.runtime import Context, EMA, EpochBatchSampler, lr_multiplier


class TinyStage:
    def __init__(self, config=None, model_config=None, device=None, resume=False):
        self.model = torch.nn.Linear(1, 1).to(device or "cpu")
        self.statistics = None

    def set_loss(self, loss):
        pass

    def loss(self, model, batch):
        prediction = model(batch["images"])
        loss = ((prediction - batch["target"]) ** 2).mean()
        return {"loss_total": loss}


class TinyData(torch.utils.data.Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, index):
        x = torch.tensor([index / 5.])
        return {"images": x, "target": 2 * x + .3}


def test_sampler_complete_and_resume_without_loading_old_batches():
    samplers = [EpochBatchSampler(7, 2, rank=r, world_size=3, seed=11, epoch=4) for r in range(3)]
    shards = [list(s) for s in samplers]
    all_indices = [i for shard in shards for batch in shard for i in batch]
    assert set(all_indices) == set(range(7))
    assert len(all_indices) == 9
    for rank in range(3):
        resumed = list(EpochBatchSampler(7, 2, rank=rank, world_size=3, seed=11, epoch=4, start_batch=1))
        assert resumed == shards[rank][1:]


@pytest.mark.parametrize("stage,epochs,batch,peak_lr,final_lr", [
    ("perception", 12, 64, 5e-4, 1e-4),
    ("autoencoder", 20, 32, 1e-4, 5e-6),
    ("world_pretrain", 100, 64, 1e-4, 1e-6),
    ("joint_finetune", 100, 192, 1e-4, 1e-6),
])
def test_epoch_recipes_and_optimizer_lr_endpoints(stage, epochs, batch, peak_lr, final_lr):
    settings = load_config(f"configs/train/{stage}.yaml")["training"]
    assert settings["epochs"] == epochs and "max_steps" not in settings
    assert settings["global_batch"] == batch
    assert settings["batch_size"] * settings["accumulation_steps"] * settings["expected_world_size"] == batch
    assert not settings.get("phases")
    total_updates = 9001 * epochs
    warmup = settings["warmup_steps"]
    schedule = partial(lr_multiplier, total_updates=total_updates, warmup_updates=warmup,
                       min_lr_ratio=settings["min_lr_ratio"],
                       last_update_min=settings.get("last_update_min", stage == "perception"))
    peak_update = max(0, warmup - 1)
    assert settings["lr"] * schedule(peak_update) == pytest.approx(peak_lr)
    assert settings["lr"] * schedule(total_updates - 1) == pytest.approx(final_lr)


def test_short_accumulation_group_matches_combined_batch():
    torch.manual_seed(4)
    one = torch.nn.Linear(1, 1)
    two = copy.deepcopy(one)
    x, y = torch.tensor([[.1], [.2], [.4]]), torch.tensor([[.3], [.8], [1.]])
    group = [{"images": x[:2], "target": y[:2]}, {"images": x[2:], "target": y[2:]}]
    settings = {"precision": "fp32", "grad_clip": 1000.}
    opt = torch.optim.SGD(one.parameters(), lr=.1)
    engine.update_group(one, TinyStage(), group, opt, settings, Context(0, 1, torch.device("cpu")))
    opt2 = torch.optim.SGD(two.parameters(), lr=.1)
    ((two(x) - y) ** 2).mean().backward()
    opt2.step()
    for a, b in zip(one.parameters(), two.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=2e-8)


@pytest.mark.parametrize("phases,stop", [
    ([], 1),
    ([{"epochs": 1, "schedule_epochs": 4}, {"epochs": 1, "lr": .01}], 2),
])
def test_training_resume_matches_uninterrupted(tmp_path, phases, stop):
    from galadrive.training.components import build_optimizer
    backend = engine.TrainingBackend(TinyStage, lambda *a, **k: TinyData(),
        lambda *a, **k: {"data": "fixed"}, build_optimizer, lambda *a: None, ())
    def cfg(output):
        return {"stage": "perception", "training": {"output_dir": str(output), "seed": 7,
                "batch_size": 2, "accumulation_steps": 2, "workers": 0, "precision": "fp32",
                "global_batch": 4, "expected_world_size": 1, "lr": .05, "grad_clip": 100.,
                "warmup_steps": 0, "save_every": 1, "log_every": 100, "validation_every": 0,
                "epochs": 2, "phases": phases}}
    ctx = Context(0, 1, torch.device("cpu"))
    full, interrupted = cfg(tmp_path / "full"), cfg(tmp_path / "resumed")
    engine.train(full, {}, {}, ctx, backend=backend)
    engine.train(interrupted, {}, {}, ctx, max_updates=stop, backend=backend)
    engine.train(interrupted, {}, {}, ctx, resume=tmp_path / "resumed/latest.pt", backend=backend)
    a = torch.load(tmp_path / "full/latest.pt", weights_only=False)
    b = torch.load(tmp_path / "resumed/latest.pt", weights_only=False)
    assert a["cursor"] == b["cursor"]
    assert b["global_step"] == b["cursor"]["step"] == 4
    assert b["updates_per_epoch"] == 2 and b["cursor"]["batch"] == 0
    assert b["cursor"]["epoch"] == (1 if phases else 2)
    logs = [json.loads(line) for line in (tmp_path / "resumed/train.jsonl").read_text().splitlines()]
    updates = [entry for entry in logs if entry["event"] == "train"]
    assert updates[0]["lr_used"] == pytest.approx([.05])
    assert updates[-1]["lr_used"] == pytest.approx([(.01 if phases else .05) * .01])
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)


def _ddp_worker(rank, rendezvous, destination):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(19)
        model = torch.nn.Linear(1, 1)
        ema = EMA(model, .5)
        ddp = DistributedDataParallel(model)
        x = torch.arange(1 + rank * 3, 4 + rank * 3, dtype=torch.float32)[:, None] / 10
        group = [{"images": x[:2], "target": x[:2] * 2}, {"images": x[2:], "target": x[2:] * 2}]
        optimizer = torch.optim.SGD(ddp.parameters(), lr=.1)
        engine.update_group(ddp, TinyStage(), group, optimizer, {"precision": "fp32", "grad_clip": 100.},
                            Context(rank, 2, torch.device("cpu")))
        ema.update(model)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict()}, Path(destination) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_ddp_accumulation_and_ema_identical_between_ranks(tmp_path):
    try:
        mp.spawn(_ddp_worker, args=(str(tmp_path / "rendezvous"), str(tmp_path)), nprocs=2, join=True)
    except mp.ProcessRaisedException as error:
        if "Operation not permitted" in str(error) and "ProcessGroupGloo" in str(error):
            pytest.skip("This execution environment prohibits Gloo socket creation")
        raise
    rank = [torch.load(tmp_path / f"rank{r}.pt", weights_only=False) for r in range(2)]
    torch.manual_seed(19)
    reference = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(reference.parameters(), lr=.1)
    x = torch.arange(1, 7, dtype=torch.float32)[:, None] / 10
    ((reference(x) - 2 * x) ** 2).mean().backward()
    optimizer.step()
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(rank[0]["model"][key], value, rtol=0, atol=1e-7)
        torch.testing.assert_close(rank[0]["model"][key], rank[1]["model"][key], rtol=0, atol=0)
        torch.testing.assert_close(rank[0]["ema"]["model"][key], rank[1]["ema"]["model"][key], rtol=0, atol=0)


def test_no_sync_scope_covers_forward_and_backward(monkeypatch):
    from contextlib import contextmanager
    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(1, 1)
            self.unsynchronized = False
            self.scopes = []

        @contextmanager
        def no_sync(self):
            self.unsynchronized = True
            try:
                yield
            finally:
                self.unsynchronized = False

        def forward(self, x):
            value = self.layer(x)
            flag = self.unsynchronized
            self.scopes.append(flag)
            def assert_scope(gradient):
                assert self.unsynchronized == flag
                return gradient
            value.register_hook(assert_scope)
            return value
    monkeypatch.setattr(engine, "DistributedDataParallel", Wrapped)
    model = Wrapped()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    batch = {"images": torch.ones(2, 1), "target": torch.zeros(2, 1)}
    engine.update_group(model, TinyStage(), [batch, batch], optimizer,
                        {"precision": "fp32", "grad_clip": 100.}, Context(0, 1, torch.device("cpu")))
    assert model.scopes == [True, False]
    assert not model.unsynchronized
