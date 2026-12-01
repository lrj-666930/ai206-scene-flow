from pathlib import Path
import sys


def replace(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after)


root = Path(sys.argv[1])
model = root / "src/models/fastnsf.py"
runner = root / "src/runner.py"
src = model.read_text()
loop = src[src.index("        for itr_ in range(self.iteration_num):"):src.index("        if self.verbose:")]
diagnostic = replace(loop, "            if loss <= best_forward['loss']:\n",
                     "            losses.append(loss.detach())\n"
                     "            if loss <= best_forward['loss']:\n"
                     "                export_step = itr_ + 1\n")
diagnostic = replace(diagnostic, "                break\n", "                stopped = True\n                break\n")
extra = ("    def vehicle81_iterate(self, net, dt, pc0, optimizer, patience):\n"
         "        best_forward = {'loss': torch.inf}\n"
         "        early_stopping = EarlyStopping(patience=patience, min_delta=self.min_delta)\n"
         "        losses, export_step, stopped = [], None, False\n" +
         diagnostic + "        return best_forward, losses, export_step, stopped\n\n")
src = replace(src, loop, "        if getattr(self, 'vehicle81_target', False):\n"
              "            from sequence_fork import fork\n"
              "            return fork(self, net, dt, pc0, pc1, optimizer)\n\n" + loop)
src = replace(src, "    def range_limit_(self, pc):\n", extra + "    def range_limit_(self, pc):\n")
src = replace(src, '            batch_final_flow.append(final_flow)\n',
              '            if getattr(self, "vehicle81_target", False):\n'
              '                self.vehicle81_range_mask = rm0\n'
              '            batch_final_flow.append(final_flow)\n')
compile(src, str(model), "exec")
model.write_text(src)

src = runner.read_text()
src = replace(src, "        for batch in iter_bar:\n", "        for sequence_index, batch in enumerate(iter_bar, 1):\n")
src = replace(src, "            current_scene_id = batch['scene_id'][0] \n",
              "            from fastnsf_export import timestamp\n"
              "            current_scene_id = batch['scene_id'][0]\n"
              "            self.model.vehicle81_target = sequence_index == 19\n"
              "            if self.model.vehicle81_target:\n"
              "                assert current_scene_id == '25e5c600-36fe-3245-9cc0-40ef91620c22'\n"
              "                assert timestamp(batch) == '315966113460081000'\n")
src = replace(src, "        iter_bar.close()\n",
              "            if self.model.vehicle81_target:\n"
              "                break\n"
              "        iter_bar.close()\n")
src = replace(src, "            self.metrics.step(v1_dict, v2_dict, ssf_dict)\n",
              "            if export and self.model.vehicle81_target:\n"
              "                for label, (residual, elapsed) in self.model.vehicle81_records.items():\n"
              "                    alternate_flow = pose_flow.clone()\n"
              "                    nonground = torch.where(~batch['gm0'])[0]\n"
              "                    indices = nonground[self.model.vehicle81_range_mask]\n"
              "                    alternate_flow[indices] += residual.detach()\n"
              "                    if label == 'A':\n"
              "                        assert torch.equal(alternate_flow, final_flow)\n"
              "                    scores = evaluate_leaderboard(alternate_flow[eval_mask], pose_flow[eval_mask],\n"
              "                                                  pc0[eval_mask], gt_flow[eval_mask],\n"
              "                                                  batch['flow_is_valid'][eval_mask],\n"
              "                                                  batch['flow_category_indices'][eval_mask])\n"
              "                    save_pair(Path(export) / label, batch, pc0, alternate_flow, pose_flow,\n"
              "                              scores, elapsed, self.device)\n"
              "            self.metrics.step(v1_dict, v2_dict, ssf_dict)\n")
compile(src, str(runner), "exec")
runner.write_text(src)
