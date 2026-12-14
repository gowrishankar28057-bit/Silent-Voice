from huggingface_hub import snapshot_download
snapshot_download(repo_id='pat2echo/fall-detection-posture-classification', repo_type='dataset', local_dir='data/demo', allow_patterns=['train/*.mp4','train/labels/*.csv','valid/*.mp4','valid/labels/*.csv'])
