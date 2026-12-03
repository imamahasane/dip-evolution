from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"            
FIGURES = RESULTS / "figures"         
EQUATIONS = RESULTS / "equations"     
WEIGHTS = ROOT / "weights"            
THIRD_PARTY = ROOT / "third_party"    

for _d in (RESULTS, FIGURES, EQUATIONS):
    _d.mkdir(parents=True, exist_ok=True)


def weight(name: str) -> str:
    p = WEIGHTS / name
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing. Run:  python scripts/download_models.py")
    return str(p)

