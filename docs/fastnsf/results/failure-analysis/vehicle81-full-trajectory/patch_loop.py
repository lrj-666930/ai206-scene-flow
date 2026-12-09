from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
start = source.index("    def vehicle81_iterate(")
end = source.index("    def range_limit_", start)
loop = source[start:end]
old = """            if early_stopping.step(loss) and 'flow' in best_forward: # at least one step
                stopped = True
                break
"""
assert loop.count(old) == 1
loop = loop.replace(old, "")
anchor = "            losses.append(loss.detach())\n"
assert loop.count(anchor) == 1
loop = loop.replace(anchor, anchor + """            with torch.no_grad():
                self.trajectory_flows[itr_].copy_((pc0_to_pc1 - pc0).reshape(-1, 3)[self.trajectory_indices])
""")
source = source[:start] + loop + source[end:]
compile(source, str(path), "exec")
path.write_text(source)
