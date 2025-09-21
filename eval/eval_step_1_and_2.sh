infer_dir=null
task=908

institutions=(internal-all external-all Cohort1 Cohort2 Cohort3 External)

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--task)
      task="$2"
      shift 2
      ;;
    -p|--path)
      infer_dir="$2"
      shift 2
      ;;
  esac
done

# change current dir to the script directory
cd "$(dirname "$0")"

python 1_case_eval.py $task $infer_dir
for institution in "${institutions[@]}"; do
  python 2_set_eval.py $task $infer_dir $institution
done
