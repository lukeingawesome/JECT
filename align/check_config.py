"""Confirm that align/train.sh builds exactly the configuration of a finished alignment run."""
import json, os, shlex, subprocess, sys
from dataclasses import asdict, fields

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import Config  # noqa: E402

PATHS = {"manifest_csv", "ject_checkpoint", "out_dir"}
REMOVED = {"ct_type_cond", "batch_by_type"}       # options no longer in config.py; reported, not compared
GLOBAL_BATCH = 192


def config_from_train_sh():
    env = dict(os.environ, DRY_RUN="1", MANIFEST="MANIFEST", CHECKPOINT="CHECKPOINT", OUT="OUT")
    cmd = subprocess.run(["bash", os.path.join(HERE, "train.sh")], env=env, capture_output=True, text=True, check=True).stdout
    argv = shlex.split(cmd)
    nproc = int(next(a.split("=", 1)[1] for a in argv if a.startswith("--nproc_per_node=")))
    argv = argv[argv.index("train.py") + 1:]
    if len(argv) % 2 or not all(f.startswith("--") for f in argv[::2]):
        raise SystemExit(f"train.sh passes a malformed argument list: {argv}")
    kinds = {f.name: type(getattr(Config(), f.name)) for f in fields(Config)}
    kw = {}
    for flag, value in zip(argv[::2], argv[1::2]):
        name = flag[2:]
        t = kinds.get(name)
        if t not in (bool, int, float, str):
            raise SystemExit(f"{flag}: not a scalar option of config.py, train.py cannot set it")
        if t is bool and value.lower() not in ("true", "false"):
            raise SystemExit(f"{flag} {value}: train.py reads only True/False")
        kw[name] = value.lower() == "true" if t is bool else t(value)
    return Config(**kw), nproc


def main(path):
    saved = json.load(open(path))
    cfg, nproc = config_from_train_sh()
    ours = asdict(cfg)
    diff = {}
    for k, v in ours.items():
        if k in PATHS:
            continue
        a, b = (list(v) if isinstance(v, tuple) else v), saved.get(k)
        if a != b or type(a) is not type(b):                  # 1 == True and 15 == 15.0 are not the same setting
            diff[k] = (b, a)
    if cfg.batch_size * nproc != GLOBAL_BATCH:
        diff["global_batch"] = (GLOBAL_BATCH, f"{cfg.batch_size} x {nproc} GPUs")
    missing = sorted(set(saved) - set(ours) - REMOVED) + [k for k in sorted(PATHS) if not isinstance(saved.get(k), str) or not saved.get(k)]
    print("paths in the run:", {k: saved.get(k) for k in sorted(PATHS)})
    print("removed options, value in the run:", {k: saved[k] for k in sorted(REMOVED) if k in saved})
    if diff or missing:
        print("MISMATCH (run, train.sh):", diff, "| fields missing or empty:", missing)
        sys.exit(1)
    print(f"OK: all {len(ours) - len(PATHS)} settings equal")


if __name__ == "__main__":
    main(sys.argv[1])
