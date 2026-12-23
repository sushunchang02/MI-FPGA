# MI-FPGA

Two-Stage Accumulation-Based Local Learning on an FPGA for Motor Imagery EEG Decoding

Research artifact for the IEEE TBioCAS manuscript by Shunchang Su, Xianghong Lin, Xiangwen Wang and Falin Wang. See the [experiment guide](docs/EXPERIMENTS.md), [hardware guide](hardware/README.md) and [external dependencies](THIRD_PARTY.md).

## Scope

The release includes training code, FPGA sources and analysis utilities. Data, checkpoints, board logs, original remote runs and generated vendor components are excluded. The consolidated scripts have not been validated end to end against the final reported results.

## Software

The original runtime uses Windows x64, Python 3.11, a CUDA-capable NVIDIA GPU, PyTorch 2.5.1+cu124 and the Windows NVRTC library. It has no CPU training fallback. Use an isolated environment, from this directory. Keep assertions enabled. Do not use Python -O.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python training/filter_openbmi.py D:/data/openbmi
python training/prepare.py
python training/train.py --method pulse --fold 1 --seed 42 --smoke
~~~

OpenBMI expects session1/s1/sess01_subj1_EEG_MI.mat and corresponding files through session 2, subject 54. Only EEG_MI_train is read. Filtering is continuous within each record. Use a fresh work directory for each preparation. The first 40 unlabeled trials of session 1 set per-subject normalization. Training-subject calibration arrays are used for batch normalization. The default score includes calibration trials. Training trials are shuffled by seed + 10000 × zero-based epoch.

MI_CACHE overrides work/cache (x.npy, y.npy, cal.npy, dataset.json). MI_OUT overrides work for filtered files and run outputs. The two variables are independent. Keep data, traces, models and private paths outside the release. Resume only trusted local checkpoints with identical configuration. Smoke outputs are separate and unsuitable for inference about performance.

~~~powershell
foreach ($method in 'pulse','bptt','opzo','ppprop') {
  foreach ($seed in 42,17,101) {
    foreach ($fold in 1..6) {
      python training/train.py --method $method --seed $seed --fold $fold
      if ($LASTEXITCODE) { throw "Training failed" }
    }
  }
}
python analysis/summarize.py work/runs
~~~

Each run writes configuration, progress, epoch summaries, event traces, final checkpoint, predictions and subject metrics. The summary requires complete groups. It averages held-out subjects per seed and reports sample SD across seeds. It does not compute inferential statistics.

For the reconstructed IV-2b path, provide B01T.mat through B09T.mat in the BNCI MATLAB format. Use `python training/prepare_iv2b.py D:/data/iv2b`, then `python training/train.py --dataset iv2b --method pulse --fold 1 --seed 42`. Use folds 1–3. Confirm the event time origin and source sessions before interpreting this reconstruction.

## Data and citations

Obtain [OpenBMI](https://gigadb.org/dataset/100542) and [BCI Competition IV](https://bbci.de/competition/iv/download/) under their respective terms. The IV-2b reader expects converted BNCI MATLAB files, not the competition GDF files. Cite the data providers and original methods. See CITATION.cff for this project. No external service receives data from these scripts.


## License

Project code and documentation are available under the [MIT License](LICENSE). External software and datasets retain their respective terms.
