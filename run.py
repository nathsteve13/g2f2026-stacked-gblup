import argparse

parser = argparse.ArgumentParser(description="Stacked GBLUP with GxE, corn yield forecast for G2F 2026")
sub = parser.add_subparsers(dest="step", required=True)
sub.add_parser("download", help="get the data").add_argument("source", help="link from the organizers, or your zip / folder")
sub.add_parser("check", help="check that the data files are the right ones")
sub.add_parser("prepare", help="turn the DNA files into arrays")
sub.add_parser("evaluate", help="test on old years").add_argument("--years", nargs="+", type=int, default=[2020, 2021, 2022, 2023, 2024])
sub.add_parser("predict", help="make the 2026 file").add_argument("--lines", action="store_true", help="also use the DNA groups and public trials of the parent lines")
args = parser.parse_args()

if args.step == "download":
    from model.download import download

    download(args.source)
elif args.step == "check":
    from model.download import check_files

    check_files()
elif args.step == "prepare":
    from model.dna import prepare

    prepare()
elif args.step == "evaluate":
    from model.score import YEARS, evaluate

    if not set(args.years) <= set(YEARS):
        parser.error(f"test years are {YEARS}")
    evaluate(args.years)
else:
    from model.submit import predict

    predict(args.lines)
