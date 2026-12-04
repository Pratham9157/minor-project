# source this: sets KAGGLE_API_TOKEN from ~/.kaggle/kaggle.json without printing it
export KAGGLE_API_TOKEN="$(python -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['key'])")"
export PYTHONIOENCODING=utf-8
