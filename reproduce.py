"""Run from any working directory. Local outputs may contain restricted records."""
import argparse
from pathlib import Path
import sys
import subprocess

STAGES = ("split","extract","stats","train","embed","classify","plot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("all",)+STAGES)
    parser.add_argument("--data",type=Path,help="Parent of RAVDESS and the five dog folders")
    parser.add_argument("--work",type=Path,required=True,help="Private output directory outside the repository")
    parser.add_argument("--gpu-python",help="CUDA interpreter for train and embed in all mode")
    args = parser.parse_args()
    out = args.work.resolve()
    here = Path(__file__).resolve().parent
    if out == here or here in out.parents:
        parser.error("Use an external work directory")
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all","split"):
        folders = ["RAVDESS","angry","anxious","happy","lonely","sad"]
        if not args.data or not all((args.data/f).is_dir() for f in folders):
            parser.error("Check --data against DATA_SOURCES.md")
        if any(out.iterdir()):
            parser.error("Splitting requires an empty work directory")
    if args.stage == "all":
        if not args.gpu_python:
            parser.error("Supply --gpu-python for the two CUDA stages")
        for stage in STAGES:
            exe = args.gpu_python if stage in ("train","embed") else sys.executable
            subprocess.run([exe,"-B",__file__,stage,"--work",str(out),"--data",str(args.data)],check=True)
    elif args.stage == "split":
        import torch
        import wavlm_pipeline as w
        torch.set_num_threads(1)
        w.prepare_splits(args.data.resolve(),out,w.CFG["seed"])
    elif args.stage == "extract":
        from acoustics import extract
        extract(out)
    elif args.stage == "stats":
        from analysis import analyze
        analyze(out)
    elif args.stage in ("train","embed"):
        import wavlm_pipeline as w
        getattr(w,args.stage)(out)
    elif args.stage == "classify":
        from classifiers import classify
        classify(out)
    else:
        from plots import plot
        plot(out, out if (out/"runs.csv").exists() else here/"results")


if __name__ == "__main__":
    main()
