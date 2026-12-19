import argparse


def main():
    ap = argparse.ArgumentParser(prog="ajb")
    ap.add_argument("step", choices=["labels", "drift", "attack", "report"])
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.step == "labels":
        from . import labels
        labels.run(refresh=args.refresh)
    elif args.step == "drift":
        from . import drift
        drift.run()
    elif args.step == "attack":
        from . import attack
        attack.run()
    elif args.step == "report":
        from . import report
        report.run()


if __name__ == "__main__":
    main()
