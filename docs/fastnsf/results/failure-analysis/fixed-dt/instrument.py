"""Add trace collection to an isolated checkout with the original export patch."""

from pathlib import Path
import sys


def change(path, edits):
    source = path.read_text(encoding="utf-8")
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f"Expected a single source match in {path}: {before}")
        source = source.replace(before, after)
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8")


source = Path(sys.argv[1])
change(source / "src/models/fastnsf.py", [
    (
        "        net.train()\n",
        "        net.train()\n"
        "        initial_weights = [p.detach().clone() for p in net.parameters()]\n",
    ),
    (
        "        params = net.parameters()\n",
        "        from trace_vehicle81 import use_locked_distance_map\n"
        "        dt.D = use_locked_distance_map(dt.D)\n"
        "        params = net.parameters()\n",
    ),
    (
        "        for itr_ in range(self.iteration_num):\n",
        "        losses = []\n        export_step = None\n        stopped = False\n"
        "        for itr_ in range(self.iteration_num):\n",
    ),
    (
        "            if loss <= best_forward['loss']:\n",
        "            losses.append(loss.detach())\n"
        "            if loss <= best_forward['loss']:\n"
        "                export_step = itr_ + 1\n",
    ),
    (
        "            if early_stopping.step(loss) and 'flow' in best_forward: # at least one step\n"
        "                break\n",
        "            if early_stopping.step(loss) and 'flow' in best_forward: # at least one step\n"
        "                stopped = True\n                break\n",
    ),
    (
        "        return best_forward\n",
        "        self.vehicle81_trace = dict(\n"
        "            losses=losses, export_step=export_step, stopped=stopped,\n"
        "            initial_weights=initial_weights, distance_map=dt.D.detach(), inputs=(pc0, pc1),\n"
        "            seed=torch.initial_seed(), patience=self.early_patience,\n"
        "            min_delta=self.min_delta, itr_num=self.iteration_num,\n"
        "        )\n"
        "        return best_forward\n",
    ),
])
change(source / "src/runner.py", [
    (
        "        model_seconds = end_model(self.device, start) if export else None\n",
        "        model_seconds = end_model(self.device, start) if export else None\n"
        "        if export:\n"
        "            from trace_vehicle81 import write_trace\n"
        "            write_trace(export, self.model.vehicle81_trace)\n"
        "            del self.model.vehicle81_trace\n",
    ),
])
