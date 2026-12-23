# Experiment guide

Run training/train.py from the repository root. OpenBMI uses folds 1–6 and seeds 42, 17 and 101. Defaults are 20 epochs, W8F8 and a learning rate of 0.01. The forward path and eligibility traces use floating point.

| Experiment | Options |
|---|---|
| Two-stage local learning | --method pulse |
| Comparison rules | --method bptt, --method opzo or --method ppprop |
| Class-wise head only | --head-only |
| Every-trial readout | --method readout |
| Fixed feedback | --feedback fixed |
| Global, sampled or dense | --policy global, --policy prob or --policy dense |
| Direct updates | --fraction 0 |
| Matched scheduling | --policy periodic or --policy uniform |

Matched scheduling requires a completed class-wise run for the same configuration. Scheduling, direct-update and IV-2b paths are reconstructions. Confirm these against the original records before interpreting results. Software changes count altered values. Hardware writes count port transactions.

## Optional board analysis

analysis/board.py expects user-supplied aggregate CSVs under results/board/. Supply summary.csv with a method column and, for each method, METHOD_epochs.csv and METHOD_transport.csv. All three tables require steps, cycles, state_reads, state_writes, weight_writes, residue_writes, rail_J and power_valid. The script assumes 125 MHz and 128000 valid training steps per method. It reports single-run VCCINT estimates. See the hardware guide for additional requirements.
