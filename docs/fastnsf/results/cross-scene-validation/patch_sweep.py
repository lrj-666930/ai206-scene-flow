from pathlib import Path
import runpy
import sys

runpy.run_path(str(Path(__file__).with_name("patch_sequence.py")))
runner = Path(sys.argv[1]) / "src/runner.py"
source = runner.read_text()
start = source.index("            self.model.vehicle81_target = sequence_index == 19")
end = source.index("            iter_bar.set_description", start)
source = source[:start] + (
    "            from sequence_fork import select_pair\n"
    "            select_pair(self.model, sequence_index, current_scene_id, timestamp(batch))\n"
    "            self.model.vehicle81_target = True\n"
) + source[end:]
source = source.replace("            if self.model.vehicle81_target:\n                break\n",
                        "            if sequence_index == int(os.environ['AI206_LIMIT']):\n                break\n")
source = source.replace("if label == 'A':", "if label == 'p10':")
source = source.replace("save_pair(Path(export) / label,", "save_pair(Path(export) / label,")
compile(source, str(runner), "exec")
runner.write_text(source)
