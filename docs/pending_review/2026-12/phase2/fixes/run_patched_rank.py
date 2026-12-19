"""Runs ../quantum_project_code.py (the project's own quantum code, level 3, 1/r on a line) against another copy of the nbody
files, with no rule replaced by hand. Usage: python run_patched_rank.py <folder holding the patched nbody .py files>"""
import sys, io, os
here = os.path.dirname(os.path.abspath(__file__)); script = os.path.join(here, "..", "quantum_project_code.py"); patched = os.path.abspath(sys.argv[1])
src = io.open(script, encoding="utf-8").read(); old = 'sys.path[:0] = [os.path.join(R, "nbody"), R]'; assert src.count(old) == 1
src = src.replace(old, f"sys.path[:0] = [{patched!r}, os.path.dirname({patched!r})]"); sys.path.insert(0, os.path.dirname(script)); sys.argv = [script, "asis"]
print("nbody files from:", patched, flush=True); exec(compile(src, script, "exec"), {"__name__": "__main__", "__file__": script})
import quantum_algebra; print("module used:", quantum_algebra.__file__)
